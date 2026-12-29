import io
import os
import uuid
from datetime import datetime, timezone

import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS
from supabase import Client, create_client

st.set_page_config(page_title="Daltel AI", page_icon="🤖", layout="centered")

TABLE_NAME = "daltel_chats"
BUCKET_NAME = "daltel-uploads"
DEFAULT_MODEL = "gemini-2.5-flash"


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


def upload_to_supabase(supabase: Client | None, uploaded_file) -> str | None:
    if not supabase or uploaded_file is None:
        return None
    ext = os.path.splitext(uploaded_file.name)[1].lower() or ".bin"
    object_path = f"{st.session_state.thread_id}/{uuid.uuid4().hex}{ext}"
    data = uploaded_file.getvalue()
    supabase.storage.from_(BUCKET_NAME).upload(
        path=object_path,
        file=data,
        file_options={"content-type": uploaded_file.type or "application/octet-stream"},
    )
    return object_path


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


def save_thread(supabase: Client | None, thread_id: str, title: str, messages: list[dict]) -> None:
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


def synthesize_speech(text: str, lang: str = "en") -> bytes | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    # Keep TTS manageable on mobile/cloud
    tts = gTTS(text=cleaned[:1200], lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


# Session state defaults
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None

gemini_client, supabase_client, missing_keys = init_clients()

st.title("Daltel AI")
st.caption("Streamlit + Gemini + Supabase (daltel_chats & daltel-uploads)")

if missing_keys:
    st.error(
        "Missing secrets in Streamlit Cloud **Settings > Secrets**: "
        + ", ".join(missing_keys)
    )

# Sidebar: threads & voice/media controls
with st.sidebar:
    st.header("Threads")
    if st.button("New Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.last_audio = None
        st.rerun()

    for row in load_threads(supabase_client):
        label = row.get("title") or row["thread_id"][:8]
        if st.button(label, key=f"t_{row['thread_id']}", use_container_width=True):
            st.session_state.thread_id = row["thread_id"]
            st.session_state.messages = row.get("messages") or []
            st.rerun()

    st.divider()
    st.header("Voice & Attachments")
    auto_speak = st.toggle("Read replies aloud (TTS)", value=True)
    tts_lang = st.selectbox("Voice language", ["en", "sw", "fr"], index=0)
    uploaded_file = st.file_uploader(
        "Attach image or file",
        type=["png", "jpg", "jpeg", "webp", "pdf", "txt"],
    )
    voice_clip = st.audio_input("Record voice prompt")

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("storage_path"):
            st.caption(f"Stored in `{BUCKET_NAME}`: `{msg['storage_path']}`")

if st.session_state.last_audio:
    st.audio(st.session_state.last_audio, format="audio/mp3")

# Chat input
prompt = st.chat_input("Message Daltel AI...")

if prompt or voice_clip is not None:
    if not gemini_client:
        st.stop()

    user_text = (prompt or "").strip() or "Please listen to and respond to this voice note."
    storage_path = upload_to_supabase(supabase_client, uploaded_file)

    user_entry = {"role": "user", "content": user_text}
    if storage_path:
        user_entry["storage_path"] = storage_path
    st.session_state.messages.append(user_entry)

    with st.chat_message("user"):
        st.markdown(user_text)
        if storage_path:
            st.caption(f"Uploaded to `{BUCKET_NAME}`: `{storage_path}`")

    # Build Gemini contents (text + optional image/audio)
    contents: list = []
    if uploaded_file is not None and (uploaded_file.type or "").startswith("image/"):
        contents.append(
            types.Part.from_bytes(
                data=uploaded_file.getvalue(),
                mime_type=uploaded_file.type,
            )
        )
    if voice_clip is not None:
        contents.append(
            types.Part.from_bytes(
                data=voice_clip.getvalue(),
                mime_type=voice_clip.type or "audio/wav",
            )
        )
    contents.append(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = gemini_client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=contents,
            )
            reply_text = response.text or "(No text returned.)"
            st.markdown(reply_text)

    st.session_state.messages.append({"role": "assistant", "content": reply_text})

    title = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "Daltel Chat",
    )
    save_thread(supabase_client, st.session_state.thread_id, title, st.session_state.messages)

    if auto_speak:
        try:
            audio_bytes = synthesize_speech(reply_text, lang=tts_lang)
            if audio_bytes:
                st.session_state.last_audio = audio_bytes
                st.audio(audio_bytes, format="audio/mp3")
        except Exception as exc:
            st.caption(f"Voice playback skipped: {exc}")










