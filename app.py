import base64
import hashlib
import io
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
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
FALLBACK_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]
MODEL_TIMEOUT_SECONDS = 25
LOGO_PATH = Path("assets/daltel_logo.png")
USER_LOGO_PATH = Path("assets/user_logo.png")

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
  <defs>
    <linearGradient id="ug" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="55%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#10B981"/>
    </linearGradient>
    <radialGradient id="ubg" cx="50%" cy="25%" r="75%">
      <stop offset="0%" stop-color="#1E293B"/>
      <stop offset="100%" stop-color="#090D16"/>
    </radialGradient>
  </defs>
  <rect width="64" height="64" rx="20" fill="url(#ubg)"/>
  <rect x="2.25" y="2.25" width="59.5" height="59.5" rx="18.25" fill="none" stroke="url(#ug)" stroke-width="2.5" opacity="0.9"/>
  <circle cx="32" cy="24" r="9.5" fill="#E2E8F0"/>
  <path d="M15.5 52.5c2.2-9.8 8.8-15 16.5-15s14.3 5.2 16.5 15" fill="url(#ug)"/>
</svg>"""

DALTEL_AVATAR_URI = (
    f"data:image/svg+xml;base64,{base64.b64encode(DALTEL_SVG.encode()).decode()}"
)
USER_AVATAR_URI = (
    f"data:image/svg+xml;base64,{base64.b64encode(USER_SVG.encode()).decode()}"
)
AI_AVATAR = str(LOGO_PATH) if LOGO_PATH.exists() else DALTEL_AVATAR_URI
USER_AVATAR = str(USER_LOGO_PATH) if USER_LOGO_PATH.exists() else USER_AVATAR_URI

SUGGESTIONS = [
    ("✦", "Compare laptop specs for coding, design, and everyday work"),
    ("◎", "Give me a quick checklist for checking network logs"),
    ("▣", "Write a clear, polite reply to a customer inquiry"),
]


def get_secret(name: str, default: str = "") -> str:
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
    supabase: Client | None, data: bytes, filename: str, mime_type: str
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
        st.warning(f"Upload failed: {exc}")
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
        st.warning(f"Chat history not saved: {exc}")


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


def _synth_one_chunk(args: tuple[str, str]) -> bytes:
    chunk, lang = args
    tts = gTTS(text=chunk, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def synthesize_speech_chunks(text: str, lang: str = "en") -> list[bytes]:
    chunks = split_for_tts(text)
    if not chunks:
        return []
    if len(chunks) == 1:
        return [_synth_one_chunk((chunks[0], lang))]
    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
        return list(pool.map(_synth_one_chunk, [(c, lang) for c in chunks]))


def media_digest(media_obj) -> str:
    if media_obj is None:
        return ""
    return hashlib.sha256(media_obj.getvalue()).hexdigest()


def _call_model_with_timeout(
    client: genai.Client, model_name: str, contents: list
) -> str:
    def _invoke() -> str:
        resp = client.models.generate_content(model=model_name, contents=contents)
        return resp.text or "(No text returned.)"

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_invoke)
        return fut.result(timeout=MODEL_TIMEOUT_SECONDS)


def generate_reply_with_fallback(
    client: genai.Client,
    mode: str,
    history: list[dict],
    user_text: str,
    uploaded_file,
    camera_snap,
    voice_clip,
) -> tuple[str, str]:
    contents: list = []
    mode_instruction = (
        "Break the answer into clear, actionable steps and checkboxes."
        if mode == "Task"
        else "Be helpful, direct, and concise."
    )
    contents.append(f"System style: {mode_instruction}")

    for item in history[-5:]:
        role_label = "User" if item.get("role") == "user" else "Assistant"
        contents.append(f"{role_label}: {item.get('content', '')[:600]}")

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

    candidates: list[str] = []
    for m in [DEFAULT_MODEL, *FALLBACK_ORDER]:
        if m and m not in candidates:
            candidates.append(m)

    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            text = _call_model_with_timeout(client, candidate, contents)
            return text, candidate
        except FuturesTimeoutError as exc:
            last_exc = exc
        except Exception as exc:
            last_exc = exc

    raise RuntimeError(f"All models failed. Last error: {last_exc}")


for key, default_val in {
    "thread_id": str(uuid.uuid4()),
    "messages": [],
    "last_audio_chunks": [],
    "live_open": False,
    "mode": "Chat",
    "last_voice_hash": "",
    "last_cam_hash": "",
    "queued_prompt": None,
    "draft_preview": "",
    "dock_nonce": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

gemini_client, supabase_client, missing_keys = init_clients()
live_relay_url = get_secret("LIVE_RELAY_URL")

st.markdown(
    """
    <style>
    .sr-only {
        position: absolute;
        width: 1px; height: 1px;
        overflow: hidden; clip: rect(0 0 0 0);
        white-space: nowrap;
    }
    .main .block-container {
        padding-bottom: 7.5rem !important;
    }
    [data-testid="stBottom"] {
        display: none !important;
    }
    .daltel-pill-brand {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #F8FAFC;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .daltel-welcome {
        text-align: center;
        padding: 2.2rem 0.5rem 1.2rem 0.5rem;
    }
    .daltel-welcome h2 {
        margin: 0.85rem 0 0 0;
        font-size: 1.85rem;
        font-weight: 500;
        letter-spacing: -0.02em;
    }
    .daltel-preview-strip {
        position: fixed;
        left: 50%;
        bottom: max(4.3rem, calc(env(safe-area-inset-bottom) + 3.8rem));
        transform: translateX(-50%);
        width: min(700px, calc(100vw - 1.2rem));
        z-index: 998;
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.28rem 0.85rem;
        font-size: 0.86rem;
        color: #E2E8F0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .daltel-single-dock {
        position: fixed;
        left: 50%;
        bottom: max(0.55rem, env(safe-area-inset-bottom));
        transform: translateX(-50%);
        width: min(700px, calc(100vw - 1rem));
        z-index: 999;
        background: #141821;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.35rem 0.55rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.65);
    }
    .daltel-single-dock [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 0.3rem !important;
    }
    .daltel-single-dock .stTextInput input {
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
        padding-left: 0.25rem !important;
        color: #F8FAFC !important;
    }
    .daltel-single-dock .stButton > button,
    .daltel-single-dock [data-testid="stPopover"] > button {
        border-radius: 999px !important;
        border: none !important;
        min-height: 2.45rem !important;
        height: 2.45rem !important;
        padding: 0 !important;
    }
    .daltel-live-btn .stButton > button {
        background: #16A34A !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    </style>
    <h1 class="sr-only">Daltel AI</h1>
    """,
    unsafe_allow_html=True,
)

# Clean top bar (no model selector clutter)
t1, t2, t3, t4 = st.columns([0.9, 5.4, 0.9, 0.9], vertical_alignment="center")
with t1:
    if st.button("☰", key="nav_toggle", help="Chats & settings"):
        st.info("Open the sidebar drawer (top-left `>>` on mobile) for chats and voice settings.")
with t2:
    st.markdown(
        f'<div class="daltel-pill-brand"><img src="{AI_AVATAR}" width="22" style="border-radius:6px;" alt=""/><span>Daltel AI</span></div>',
        unsafe_allow_html=True,
    )
with t3:
    if st.button("✎", key="quick_new_chat", help="New chat"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.last_audio_chunks = []
        st.session_state.last_voice_hash = ""
        st.session_state.last_cam_hash = ""
        st.session_state.draft_preview = ""
        st.session_state.dock_nonce += 1
        st.rerun()
with t4:
    st.image(USER_AVATAR, width=34)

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
        st.session_state.draft_preview = ""
        st.session_state.dock_nonce += 1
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
    st.header("Mode & Voice")
    st.session_state.mode = st.radio(
        "Reply mode",
        ["Chat", "Task"],
        index=0 if st.session_state.mode == "Chat" else 1,
        horizontal=True,
    )
    auto_speak = st.toggle("Read full reply aloud", value=True)
    tts_lang = st.selectbox("Voice language", ["en", "sw", "fr"], index=0)

if not st.session_state.messages:
    st.markdown(
        f"""
        <div class="daltel-welcome">
            <img src="{AI_AVATAR}" width="54" style="border-radius:14px;" alt="Daltel AI"/>
            <h2>What can I help you build or solve?</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for idx, (icon, text) in enumerate(SUGGESTIONS):
        c_icon, c_txt = st.columns([0.9, 9.1], vertical_alignment="center")
        with c_icon:
            st.markdown(f"<div style='font-size:1.25rem;opacity:0.85;'>{icon}</div>", unsafe_allow_html=True)
        with c_txt:
            if st.button(text, key=f"sug_{idx}", width="stretch"):
                st.session_state.queued_prompt = text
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

uploaded_file = None
voice_clip = None
camera_snap = None
nonce = st.session_state.dock_nonce

if st.session_state.draft_preview:
    st.markdown(
        f'<div class="daltel-preview-strip">{st.session_state.draft_preview}</div>',
        unsafe_allow_html=True,
    )

# Single cylindrical bottom control panel: [+] [Ask Daltel AI... ➤] [Mic] [Live] [✕]
st.markdown('<div class="daltel-single-dock">', unsafe_allow_html=True)
d_plus, d_input, d_mic, d_live, d_clear = st.columns(
    [0.8, 5.6, 0.8, 1.15, 0.75], vertical_alignment="center"
)

with d_plus:
    with st.popover("＋", width="stretch"):
        uploaded_file = st.file_uploader(
            "Photo or file",
            type=["png", "jpg", "jpeg", "webp", "pdf", "txt"],
            key=f"dock_uploader_{nonce}",
        )

with d_input:
    with st.form(f"daltel_dock_form_{nonce}", clear_on_submit=True, border=False):
        f_col, s_col = st.columns([7.8, 1.6], vertical_alignment="center")
        with f_col:
            form_prompt = st.text_input(
                "Prompt",
                placeholder="Ask Daltel AI...",
                label_visibility="collapsed",
            )
        with s_col:
            submitted = st.form_submit_button("➤", width="stretch")

with d_mic:
    with st.popover("🎙️", width="stretch"):
        voice_clip = st.audio_input("Record voice", sample_rate=16000, key=f"dock_mic_{nonce}")

with d_live:
    st.markdown('<div class="daltel-live-btn">', unsafe_allow_html=True)
    if st.button("Live", key="dock_live_btn", width="stretch"):
        st.session_state.live_open = not st.session_state.live_open
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with d_clear:
    if st.button("✕", key="dock_clear_btn", help="Clear draft & media", width="stretch"):
        st.session_state.draft_preview = ""
        st.session_state.last_audio_chunks = []
        st.session_state.dock_nonce += 1
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.live_open:
    with st.container(border=True):
        st.caption(
            "Live Camera & Voice — snap what you want explained and add a voice question."
        )
        if live_relay_url:
            st.components.v1.iframe(live_relay_url, height=340, scrolling=False)
        camera_snap = st.camera_input(
            "Point camera at object", resolution="720p", key=f"live_cam_{nonce}"
        )
        live_voice = st.audio_input(
            "Speak to Daltel AI", sample_rate=16000, key=f"live_voice_{nonce}"
        )
        if live_voice is not None and voice_clip is None:
            voice_clip = live_voice

typed_prompt = form_prompt if submitted else ""
prompt = typed_prompt or st.session_state.queued_prompt
st.session_state.queued_prompt = None

voice_hash = media_digest(voice_clip)
cam_hash = media_digest(camera_snap)
new_voice = bool(
    voice_clip is not None and voice_hash and voice_hash != st.session_state.last_voice_hash
)
new_cam = bool(
    camera_snap is not None and cam_hash and cam_hash != st.session_state.last_cam_hash
)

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
        user_text = "Look at this camera frame and answer my voice question."
    elif new_cam:
        user_text = "Explain what is in this camera photo clearly."
    else:
        user_text = "Listen carefully and answer every part of this voice note."

    st.session_state.draft_preview = f"Last turn: {user_text}"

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
        with st.spinner("Thinking..."):
            reply_text, _used_model = generate_reply_with_fallback(
                client=gemini_client,
                mode=st.session_state.mode,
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

    if auto_speak or st.session_state.live_open:
        try:
            chunks = synthesize_speech_chunks(reply_text, lang=tts_lang)
            if chunks:
                st.session_state.last_audio_chunks = chunks
                st.rerun()
        except Exception as exc:
            st.caption(f"Voice playback skipped: {exc}")
