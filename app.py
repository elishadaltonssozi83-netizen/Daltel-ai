import base64
import hashlib
import io
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS
from supabase import Client, create_client

st.set_page_config(page_title="Daltel AI", page_icon="◇", layout="centered")

TABLE_NAME = "daltel_chats"
BUCKET_NAME = "daltel-uploads"
DEFAULT_MODEL = "gemini-3.8-flash"
MODEL_CHOICES = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]
LOGO_PATH = Path("assets/daltel_logo.png")

# Distinct Daltel AI geometric mark (not ChatGPT or Gemini)
DALTEL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="dg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0EA5E9"/>
      <stop offset="55%" stop-color="#2563EB"/>
      <stop offset="100%" stop-color="#10B981"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="18" fill="#0B1220"/>
  <polygon points="32,10 52,32 32,54 12,32" fill="none" stroke="url(#dg)" stroke-width="4.5"/>
  <circle cx="32" cy="32" r="7" fill="#38BDF8"/>
  <circle cx="32" cy="18" r="3" fill="#34D399"/>
  <circle cx="32" cy="46" r="3" fill="#34D399"/>
</svg>"""

USER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="18" fill="#1E293B"/>
  <circle cx="32" cy="24" r="10" fill="#94A3B8"/>
  <path d="M15 53c2-10 9-16 17-16s15 6 17 16" fill="#94A3B8"/>
</svg>"""

DALTEL_AVATAR_URI = (
    f"data:image/svg+xml;base64,{base64.b64encode(DALTEL_SVG.encode()).decode()}"
)
USER_AVATAR_URI = (
    f"data:image/svg+xml;base64,{base64.b64encode(USER_SVG.encode()).decode()}"
)
AI_AVATAR = str(LOGO_PATH) if LOGO_PATH.exists() else DALTEL_AVATAR_URI
USER_AVATAR = USER_AVATAR_URI

STARTER_PROMPTS = [
    ("Tech & Laptops", "Compare UK-used laptops for student coding vs office work."),
    ("Cyber Lab", "Give me a short beginner checklist for Linux log analysis."),
    ("Write & Polish", "Draft a polite WhatsApp business reply for a customer quote."),
    ("Explain Simply", "Explain how HTTPS and TLS protect a login page in 5 lines."),
]


def get_secret(name: str, default: str = "") -> str:
    """Read from Streamlit Secrets first, then environment variables."""
    try:
        if name in st.secrets and st.secrets[name] is not None:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, default).strip()


def init_clients() -> tuple[genai.Client | None, Client | None, list[str]]:
    gemini_key = get_secret("GEMINI_API_KEY")
    supabase_url = get_secret("SUPABASE_URL")
    publishable_key = get_secret("SUPABASE_KEY")
    secret_key = get_secret("SUPABASE_SECRET_KEY")

    missing = []
    if not gemini_key:
        missing.append("GEMINI_API_KEY")
    if not supabase_url:
        missing.append("SUPABASE_URL")
    if not (publishable_key or secret_key):
        missing.append("SUPABASE_KEY (or SUPABASE_SECRET_KEY)")

    gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
    supabase_key = secret_key or publishable_key
    supabase_client = (
        create_client(supabase_url, supabase_key)
        if (supabase_url and supabase_key)
        else None
    )
    return gemini_client, supabase_client, missing


def upload_bytes_to_supabase(
    supabase: Client | None,
    data: bytes,
    filename: str,
    mime_type: str,
) -> str | None:
    if not supabase or not data:
        return None
    ext = os.path.splitext(filename)[1].lower() or ".jpg"
    object_path = f"{st.session_state.thread_id}/{uuid.uuid4().hex}{ext}"
    try:
        supabase.storage.from_(BUCKET_NAME).upload(
            path=object_path,
            file=data,
            file_options={"content-type": mime_type or "application/octet-stream"},
        )
        return object_path
    except Exception as exc:
        st.warning(f"Upload to {BUCKET_NAME} failed: {exc}")
        return None


def load_threads(supabase: Client | None) -> list[dict]:
    if not supabase:
        return []
    try:
        res = (
            supabase.table(TABLE_NAME)
            .select("thread_id,title,messages,updated_at")
            .order("updated_at", desc=True)
            .limit(25)
            .execute()
        )
        return res.data or []
    except Exception as exc:
        st.sidebar.warning(f"Could not load threads: {exc}")
        return []


def save_thread(
    supabase: Client | None, thread_id: str, title: str, messages: list[dict]
) -> None:
    if not supabase:
        return
    payload = {
        "thread_id": thread_id,
        "title": title[:80] or "New Chat",
        "messages": messages,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        supabase.table(TABLE_NAME).upsert(payload, on_conflict="thread_id").execute()
    except Exception as exc:
        st.warning(f"Chat history not saved to Supabase: {exc}")


def split_for_tts(text: str, max_chars: int = 900) -> list[str]:
    cleaned = re.sub(r"[#*_`>-]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > max_chars:
            for i in range(0, len(sent), max_chars):
                part = sent[i : i + max_chars]
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.append(part.strip())
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current.strip())
            current = sent
    if current:
        chunks.append(current.strip())
    return chunks


def synthesize_speech_chunks(text: str, lang: str = "en") -> list[bytes]:
    chunks = split_for_tts(text)
    audio_parts: list[bytes] = []
    for chunk in chunks:
        tts = gTTS(text=chunk, lang=lang)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        audio_parts.append(buf.read())
    return audio_parts


def media_digest(media_obj) -> str:
    if media_obj is None:
        return ""
    return hashlib.sha256(media_obj.getvalue()).hexdigest()


def generate_reply(
    client: genai.Client,
    model_name: str,
    history: list[dict],
    user_text: str,
    uploaded_file,
    camera_snap,
    voice_clip,
) -> str:
    contents: list = []
    for item in history[-8:]:
        role_label = "User" if item.get("role") == "user" else "Daltel AI"
        contents.append(f"{role_label}: {item.get('content', '')}")

    if uploaded_file is not None:
        mime = uploaded_file.type or "application/octet-stream"
        data = uploaded_file.getvalue()
        if mime.startswith("image/") or mime == "application/pdf":
            contents.append(types.Part.from_bytes(data=data, mime_type=mime))
        elif mime.startswith("text/") or uploaded_file.name.lower().endswith(".txt"):
            text_data = data.decode("utf-8", errors="replace")[:12000]
            contents.append(f"Attached file ({uploaded_file.name}):\n{text_data}")

    if camera_snap is not None:
        contents.append(
            types.Part.from_bytes(
                data=camera_snap.getvalue(),
                mime_type=camera_snap.type or "image/jpeg",
            )
        )

    if voice_clip is not None:
        contents.append(
            types.Part.from_bytes(
                data=voice_clip.getvalue(),
                mime_type=voice_clip.type or "audio/wav",
            )
        )

    contents.append(f"User: {user_text}")
    response = client.models.generate_content(model=model_name, contents=contents)
    return response.text or "(No text returned.)"


for key, default_val in {
    "thread_id": str(uuid.uuid4()),
    "messages": [],
    "last_audio_chunks": [],
    "live_mode": False,
    "last_voice_hash": "",
    "last_cam_hash": "",
    "queued_prompt": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

gemini_client, supabase_client, missing_keys = init_clients()

st.markdown(
    """
    <style>
    .daltel-hero {
        padding: 1.5rem 1.25rem 1.1rem 1.25rem;
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.12), rgba(16, 185, 129, 0.08));
        margin-bottom: 0.9rem;
    }
    .daltel-hero h1 { margin: 0 0 0.35rem 0; font-size: 1.7rem; font-weight: 700; }
    .daltel-hero p { margin: 0; opacity: 0.88; font-size: 0.98rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

hdr_left, hdr_right = st.columns([1, 7], vertical_alignment="center")
with hdr_left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=48)
    else:
        st.image(DALTEL_AVATAR_URI, width=48)
with hdr_right:
    st.markdown("## Daltel AI")

if missing_keys:
    st.error(
        "Missing secrets in Streamlit Cloud **Settings > Secrets**: "
        + ", ".join(missing_keys)
    )

with st.sidebar:
    st.header("Chats")
    if st.button("New Chat", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.last_audio_chunks = []
        st.session_state.last_voice_hash = ""
        st.session_state.last_cam_hash = ""
        st.rerun()

    for idx, row in enumerate(load_threads(supabase_client)):
        tid = row.get("thread_id") or f"row_{idx}"
        label = row.get("title") or tid[:8]
        if st.button(label, key=f"t_{idx}_{tid}", width="stretch"):
            st.session_state.thread_id = tid
            st.session_state.messages = row.get("messages") or []
            st.session_state.last_audio_chunks = []
            st.rerun()

    st.divider()
    st.header("Model & Voice")
    model_name = st.selectbox("Model", MODEL_CHOICES, index=0)
    auto_speak = st.toggle("Read full reply aloud", value=True)
    tts_lang = st.selectbox("Voice language", ["en", "sw", "fr"], index=0)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="daltel-hero">
            <h1>Hello, how can I help today?</h1>
            <p>Ask questions, attach photos or PDFs, speak with voice notes, or open Live Chat to show objects on camera.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    chip_cols = st.columns(2)
    for i, (title, starter_text) in enumerate(STARTER_PROMPTS):
        with chip_cols[i % 2]:
            if st.button(title, key=f"starter_{i}", width="stretch", help=starter_text):
                st.session_state.queued_prompt = starter_text
                st.rerun()

for msg in st.session_state.messages:
    role = msg.get("role", "user")
    avatar = AI_AVATAR if role == "assistant" else USER_AVATAR
    with st.chat_message(role, avatar=avatar):
        st.markdown(msg.get("content", ""))
        if msg.get("storage_path"):
            st.caption(f"Attached: `{msg['storage_path']}`")

if st.session_state.last_audio_chunks:
    with st.expander("Voice reply", expanded=True):
        for part_idx, clip in enumerate(st.session_state.last_audio_chunks):
            if len(st.session_state.last_audio_chunks) > 1:
                st.caption(f"Part {part_idx + 1} of {len(st.session_state.last_audio_chunks)}")
            st.audio(clip, format="audio/mp3")

bar_plus, bar_mic, bar_live = st.columns([1, 1, 1.4])
uploaded_file = None
voice_clip = None
camera_snap = None

with bar_plus:
    with st.popover("+", width="stretch"):
        uploaded_file = st.file_uploader(
            "Photo or file",
            type=["png", "jpg", "jpeg", "webp", "pdf", "txt"],
            key="uploader_plus",
        )

with bar_mic:
    with st.popover("Mic", width="stretch"):
        voice_clip = st.audio_input("Record voice", sample_rate=16000, key="mic_popover")

with bar_live:
    st.session_state.live_mode = st.toggle(
        "Live Chat",
        value=st.session_state.live_mode,
        key="live_toggle",
    )

if st.session_state.live_mode:
    with st.container(border=True):
        st.caption("Live Camera & Voice — show an object to Daltel AI and optionally add a voice question.")
        camera_snap = st.camera_input("Show something to Daltel AI", resolution="720p", key="live_cam")
        live_clip = st.audio_input("Speak about what's on camera", sample_rate=16000, key="live_audio_input")
        if live_clip is not None and voice_clip is None:
            voice_clip = live_clip

typed_prompt = st.chat_input("Message Daltel AI...")
prompt = typed_prompt or st.session_state.queued_prompt
st.session_state.queued_prompt = None

voice_hash = media_digest(voice_clip)
cam_hash = media_digest(camera_snap)
new_voice = bool(voice_clip is not None and voice_hash and voice_hash != st.session_state.last_voice_hash)
new_cam = bool(camera_snap is not None and cam_hash and cam_hash != st.session_state.last_cam_hash)

if prompt or new_voice or new_cam:
    if not gemini_client:
        st.stop()

    if new_voice:
        st.session_state.last_voice_hash = voice_hash
    if new_cam:
        st.session_state.last_cam_hash = cam_hash

    if prompt:
        user_text = prompt.strip()
    elif new_cam and new_voice:
        user_text = "Look at this camera frame and answer my voice question about it clearly."
    elif new_cam:
        user_text = "Explain what is in this camera photo clearly and concisely."
    else:
        user_text = "Listen carefully and answer every part of this voice note."

    storage_paths = []
    if uploaded_file is not None:
        p = upload_bytes_to_supabase(
            supabase_client,
            uploaded_file.getvalue(),
            uploaded_file.name,
            uploaded_file.type or "application/octet-stream",
        )
        if p:
            storage_paths.append(p)
    if new_cam and camera_snap is not None:
        p = upload_bytes_to_supabase(
            supabase_client,
            camera_snap.getvalue(),
            "camera_snap.jpg",
            camera_snap.type or "image/jpeg",
        )
        if p:
            storage_paths.append(p)

    user_entry = {"role": "user", "content": user_text}
    if storage_paths:
        user_entry["storage_path"] = ", ".join(storage_paths)
    st.session_state.messages.append(user_entry)

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_text)
        if storage_paths:
            st.caption(f"Attached: `{', '.join(storage_paths)}`")

    with st.chat_message("assistant", avatar=AI_AVATAR):
        with st.spinner("Inspecting and thinking..."):
            reply_text = generate_reply(
                client=gemini_client,
                model_name=model_name,
                history=st.session_state.messages[:-1],
                user_text=user_text,
                uploaded_file=uploaded_file,
                camera_snap=camera_snap if new_cam else None,
                voice_clip=voice_clip if new_voice else None,
            )
            st.markdown(reply_text)

    st.session_state.messages.append({"role": "assistant", "content": reply_text})

    title = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "Daltel Chat",
    )
    save_thread(
        supabase_client,
        st.session_state.thread_id,
        title,
        st.session_state.messages,
    )

    if auto_speak or st.session_state.live_mode:
        try:
            chunks = synthesize_speech_chunks(reply_text, lang=tts_lang)
            if chunks:
                st.session_state.last_audio_chunks = chunks
                st.rerun()
        except Exception as exc:
            st.caption(f"Voice playback skipped: {exc}")











