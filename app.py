import base64
import hashlib
import io
import os
import re
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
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
MODEL_TIMEOUT_SECONDS = 8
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

SINGLE_BAR_HTML = """
<div id="daltel-dock" style="
  position:fixed;left:50%;bottom:max(10px,env(safe-area-inset-bottom));transform:translateX(-50%);
  width:min(680px,calc(100vw - 18px));height:54px;
  display:flex;align-items:center;gap:8px;padding:0 10px;
  background:#141821;border:1px solid rgba(56,189,248,.35);
  border-radius:999px;box-shadow:0 12px 32px rgba(0,0,0,.65);
  font-family:system-ui,-apple-system,sans-serif;z-index:9999;box-sizing:border-box;
">
  <button id="dt-plus" type="button" title="Attach file" style="
    width:36px;height:36px;border-radius:999px;border:none;flex:0 0 36px;
    background:rgba(255,255,255,.08);color:#f8fafc;font-size:20px;cursor:pointer;
  ">+</button>
  <input id="dt-msg" type="text" placeholder="Ask Daltel AI..." autocomplete="off" style="
    flex:1;min-width:0;border:none;outline:none;background:transparent;
    color:#f8fafc;font-size:15px;
  "/>
  <button id="dt-send" type="button" title="Send" style="
    width:34px;height:34px;border-radius:999px;border:none;flex:0 0 34px;
    background:rgba(37,99,235,.28);color:#93c5fd;font-size:15px;cursor:pointer;
  ">➤</button>
  <button id="dt-mic" type="button" title="Voice chat" style="
    width:36px;height:36px;border-radius:999px;border:none;flex:0 0 36px;
    background:transparent;color:#e2e8f0;font-size:17px;cursor:pointer;
  ">🎙</button>
  <button id="dt-live" type="button" title="Live session" style="
    height:36px;padding:0 12px;border-radius:999px;border:none;flex:0 0 auto;
    background:#16a34a;color:#fff;font-size:12px;font-weight:700;cursor:pointer;
  ">LIVE</button>
  <button id="dt-clear" type="button" title="Clear" style="
    width:30px;height:30px;border-radius:999px;border:none;flex:0 0 30px;
    background:transparent;color:#94a3b8;font-size:15px;cursor:pointer;
  ">✕</button>
</div>
<script>
(() => {
  const input = document.getElementById("dt-msg");
  const emit = (action) => {
    try {
      const parentWin = window.parent;
      const url = new URL(parentWin.location.href);
      url.searchParams.set("dt_action", action);
      url.searchParams.set("dt_q", encodeURIComponent(input.value || ""));
      url.searchParams.set("dt_ts", String(Date.now()));
      parentWin.history.replaceState({}, "", url.toString());
      parentWin.dispatchEvent(new PopStateEvent("popstate"));
    } catch (e) {}
  };
  document.getElementById("dt-send").addEventListener("click", () => {
    emit("send");
    input.value = "";
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      emit("send");
      input.value = "";
    }
  });
  document.getElementById("dt-plus").addEventListener("click", () => emit("plus"));
  document.getElementById("dt-mic").addEventListener("click", () => emit("mic"));
  document.getElementById("dt-live").addEventListener("click", () => emit("live"));
  document.getElementById("dt-clear").addEventListener("click", () => {
    input.value = "";
    emit("clear");
  });
})();
</script>
"""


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
    now = time.monotonic()
    cached = st.session_state.get("threads_cache")
    cached_at = st.session_state.get("threads_cache_at", 0.0)
    if cached is not None and (now - cached_at) < 30:
        return cached
    try:
        res = (
            supabase.table(TABLE_NAME)
            .select("thread_id,title,messages,updated_at")
            .order("updated_at", desc=True)
            .limit(25)
            .execute()
        )
        data = res.data or []
        st.session_state.threads_cache = data
        st.session_state.threads_cache_at = now
        return data
    except Exception as exc:
        st.sidebar.warning(f"Could not load threads: {exc}")
        return cached or []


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
        st.session_state.threads_cache_at = 0.0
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
    live_bg_mode: bool,
    history: list[dict],
    user_text: str,
    uploaded_file,
    camera_snap,
    voice_clip,
) -> tuple[str, str]:
    contents: list = []
    style = (
        "Break the answer into clear, actionable steps and checkboxes."
        if mode == "Task"
        else "Be helpful, natural, spoken-friendly, and concise."
    )
    if live_bg_mode:
        style += (
            " Focus first on what is visible in the background scene, objects, "
            "or surroundings, then answer the user's question directly."
        )
    contents.append(f"System style: {style}")

    for item in history[-3:]:
        role_label = "User" if item.get("role") == "user" else "Assistant"
        contents.append(f"{role_label}: {item.get('content', '')[:450]}")

    if uploaded_file is not None:
        mime = uploaded_file.type or "application/octet-stream"
        data = uploaded_file.getvalue()
        if mime.startswith("image/") or mime == "application/pdf":
            contents.append(types.Part.from_bytes(data=data, mime_type=mime))
        elif mime.startswith("text/") or uploaded_file.name.lower().endswith(".txt"):
            text_data = data.decode("utf-8", errors="replace")[:8000]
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
            msg = str(exc).lower()
            if "api key" in msg or "permission" in msg or "401" in msg or "403" in msg:
                raise
            last_exc = exc

    raise RuntimeError(f"All models failed. Last error: {last_exc}")


def reset_session_state() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.last_audio_chunks = []
    st.session_state.last_voice_hash = ""
    st.session_state.last_cam_hash = ""
    st.session_state.drawer_tab = None
    st.session_state.media_nonce += 1


for key, default_val in {
    "thread_id": str(uuid.uuid4()),
    "messages": [],
    "last_audio_chunks": [],
    "drawer_tab": None,  # None | "plus" | "mic" | "live"
    "mode": "Chat",
    "reply_format": "Text + Voice",
    "auto_fallback": True,
    "show_model_meta": False,
    "last_voice_hash": "",
    "last_cam_hash": "",
    "last_dt_ts": "",
    "queued_prompt": None,
    "media_nonce": 0,
    "threads_cache": None,
    "threads_cache_at": 0.0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

gemini_client, supabase_client, missing_keys = init_clients()
live_relay_url = get_secret("LIVE_RELAY_URL")

qp = st.query_params
dt_action = qp.get("dt_action", "")
dt_ts = qp.get("dt_ts", "")
dt_q_raw = qp.get("dt_q", "")
if dt_action and dt_ts and dt_ts != st.session_state.last_dt_ts:
    st.session_state.last_dt_ts = dt_ts
    decoded_q = urllib.parse.unquote(dt_q_raw).strip()
    if dt_action == "send" and decoded_q:
        st.session_state.queued_prompt = decoded_q
        st.session_state.drawer_tab = None
    elif dt_action == "plus":
        st.session_state.drawer_tab = (
            None if st.session_state.drawer_tab == "plus" else "plus"
        )
    elif dt_action == "mic":
        st.session_state.drawer_tab = (
            None if st.session_state.drawer_tab == "mic" else "mic"
        )
    elif dt_action == "live":
        st.session_state.drawer_tab = (
            None if st.session_state.drawer_tab == "live" else "live"
        )
    elif dt_action == "clear":
        st.session_state.drawer_tab = None
        st.session_state.last_audio_chunks = []
        st.session_state.queued_prompt = None
        st.session_state.media_nonce += 1
    for k in ("dt_action", "dt_q", "dt_ts"):
        if k in st.query_params:
            del st.query_params[k]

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
        padding-bottom: 6.2rem !important;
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
    </style>
    <h1 class="sr-only">Daltel AI</h1>
    """,
    unsafe_allow_html=True,
)

t1, t2, t3, t4 = st.columns([0.9, 5.4, 0.9, 0.9], vertical_alignment="center")
with t1:
    if st.button("☰", key="nav_toggle", help="Chats & settings"):
        st.info("Open the sidebar drawer (top-left `>>` on mobile) for chats and reply settings.")
with t2:
    st.markdown(
        f'<div class="daltel-pill-brand"><img src="{AI_AVATAR}" width="22" style="border-radius:6px;" alt=""/><span>Daltel AI</span></div>',
        unsafe_allow_html=True,
    )
with t3:
    if st.button("✎", key="quick_new_chat", help="New chat"):
        reset_session_state()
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
        reset_session_state()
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
    st.header("Chat & Voice Settings")
    st.session_state.mode = st.radio(
        "Style",
        ["Chat", "Task"],
        index=0 if st.session_state.mode == "Chat" else 1,
        horizontal=True,
    )
    st.session_state.reply_format = st.radio(
        "Reply output",
        ["Text + Voice", "Text only"],
        index=0 if st.session_state.reply_format == "Text + Voice" else 1,
        horizontal=True,
    )
    st.session_state.auto_fallback = st.toggle(
        "Auto fallback to fastest model",
        value=st.session_state.auto_fallback,
    )
    st.session_state.show_model_meta = st.toggle(
        "Show model used",
        value=st.session_state.show_model_meta,
    )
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
            st.markdown(
                f"<div style='font-size:1.25rem;opacity:0.85;'>{icon}</div>",
                unsafe_allow_html=True,
            )
        with c_txt:
            if st.button(text, key=f"sug_{idx}", width="stretch"):
                st.session_state.queued_prompt = text
                st.rerun()

for msg in st.session_state.messages:
    role = msg.get("role", "user")
    avatar = AI_AVATAR if role == "assistant" else USER_AVATAR
    with st.chat_message(role, avatar=avatar):
        st.markdown(msg.get("content", ""))
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("storage_path"):
            st.caption(f"Attached: `{msg['storage_path']}`")

audio_placeholder = st.empty()
if st.session_state.reply_format == "Text + Voice" and st.session_state.last_audio_chunks:
    with audio_placeholder.expander("Voice reply", expanded=True):
        for part_idx, clip in enumerate(st.session_state.last_audio_chunks):
            if len(st.session_state.last_audio_chunks) > 1:
                st.caption(f"Part {part_idx + 1} of {len(st.session_state.last_audio_chunks)}")
            st.audio(clip, format="audio/mp3")

uploaded_file = None
voice_clip = None
camera_snap = None
live_bg_active = False
nonce = st.session_state.media_nonce

if st.session_state.drawer_tab == "plus":
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Attach photo, PDF, or text file",
            type=["png", "jpg", "jpeg", "webp", "pdf", "txt"],
            key=f"sheet_upload_{nonce}",
        )
elif st.session_state.drawer_tab == "mic":
    with st.container(border=True):
        voice_clip = st.audio_input(
            "Record voice chat", sample_rate=16000, key=f"sheet_mic_{nonce}"
        )
elif st.session_state.drawer_tab == "live":
    with st.container(border=True):
        st.caption("Live session — capture what is in the background and ask by voice.")
        live_bg_active = True
        if live_relay_url:
            components.iframe(live_relay_url, height=340, scrolling=False)
        camera_snap = st.camera_input(
            "Capture background view", resolution="720p", key=f"sheet_cam_{nonce}"
        )
        voice_clip = st.audio_input(
            "Speak about what is in the background",
            sample_rate=16000,
            key=f"sheet_live_mic_{nonce}",
        )

components.html(SINGLE_BAR_HTML, height=0)

prompt = (st.session_state.queued_prompt or "").strip()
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
        user_text = prompt
    elif new_cam and new_voice:
        user_text = (
            "Explain what is in the background of this camera frame and answer my "
            "voice question clearly."
        )
    elif new_cam:
        user_text = "Describe what is in the background and foreground of this camera frame."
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

    meta_note = ""
    with st.chat_message("assistant", avatar=AI_AVATAR):
        with st.spinner("Thinking..."):
            if st.session_state.auto_fallback:
                reply_text, used_model = generate_reply_with_fallback(
                    client=gemini_client,
                    mode=st.session_state.mode,
                    live_bg_mode=live_bg_active or new_cam,
                    history=st.session_state.messages[:-1],
                    user_text=user_text,
                    uploaded_file=uploaded_file,
                    camera_snap=camera_snap if new_cam else None,
                    voice_clip=voice_clip if new_voice else None,
                )
            else:
                used_model = DEFAULT_MODEL
                reply_text = _call_model_with_timeout(
                    gemini_client,
                    DEFAULT_MODEL,
                    [f"User: {user_text}"],
                )
            st.markdown(reply_text)
            if st.session_state.show_model_meta:
                meta_note = f"Model: `{used_model}`"
                st.caption(meta_note)

    assistant_entry = {"role": "assistant", "content": reply_text}
    if meta_note:
        assistant_entry["meta"] = meta_note
    st.session_state.messages.append(assistant_entry)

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

    if st.session_state.reply_format == "Text + Voice":
        try:
            chunks = synthesize_speech_chunks(reply_text, lang=tts_lang)
            if chunks:
                st.session_state.last_audio_chunks = chunks
                with audio_placeholder.expander("Voice reply", expanded=True):
                    for part_idx, clip in enumerate(chunks):
                        if len(chunks) > 1:
                            st.caption(f"Part {part_idx + 1} of {len(chunks)}")
                        st.audio(clip, format="audio/mp3")
        except Exception as exc:
            st.caption(f"Voice playback skipped: {exc}")
    else:
        st.session_state.last_audio_chunks = []

