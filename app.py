import base64
import io
import json
import os
import re
import uuid
import streamlit as st
from gtts import gTTS
from google import genai
from google.genai import errors, types

st.set_page_config(
    page_title="Daltel AI",
    layout="centered",
)

MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

SYSTEM_INSTRUCTION = (
    "You are Daltel AI, built by Daltel Hub. Respond clearly, naturally, and concisely."
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

DALTEL_SVG_RAW = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">'
    '<defs>'
    '<linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#22D3EE"/>'
    '<stop offset="55%" stop-color="#6366F1"/>'
    '<stop offset="100%" stop-color="#A855F7"/>'
    '</linearGradient>'
    '</defs>'
    '<rect x="8" y="8" width="144" height="144" rx="40" fill="#0B1020"/>'
    '<circle cx="80" cy="80" r="46" fill="none" stroke="url(#g)" stroke-width="8" stroke-dasharray="210 56"/>'
    '<polygon points="80,34 116,80 80,126 44,80" fill="#E0E7FF"/>'
    '<circle cx="80" cy="80" r="14" fill="#0B1020"/>'
    '</svg>'
)

DALTEL_LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(
    DALTEL_SVG_RAW.encode("utf-8")
).decode("ascii")


def get_api_key() -> str:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    return os.getenv("GEMINI_API_KEY", "").strip()


def clean_for_speech(text: str, max_chars: int = 350) -> str:
    plain = re.sub(r"[#*_`~>\[\]()]+", " ", text)
    plain = re.sub(r"\s+", " ", plain).strip()
    return plain[:max_chars]


def text_to_speech_mp3(text: str) -> bytes | None:
    cleaned = clean_for_speech(text)
    if not cleaned:
        return None
    buf = io.BytesIO()
    tts = gTTS(text=cleaned, lang="en", slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.getvalue()


def is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in RETRYABLE_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "429",
            "unavailable",
            "overloaded",
            "high demand",
            "resource_exhausted",
            "deadline",
            "timed out",
            "timeout",
        )
    )


def build_memory_summary(threads: dict, active_id: str, max_chars: int = 800) -> str:
    notes = []
    for tid, thread in threads.items():
        if tid == active_id:
            continue
        title = thread.get("title", "Chat")
        msgs = thread.get("messages", [])
        if msgs:
            last_user = next(
                (m["content"] for m in reversed(msgs) if m["role"] == "user" and m.get("content")),
                "",
            )
            if last_user:
                notes.append(f"- {title}: {last_user[:120]}")
    if not notes:
        return ""
    return "Past conversation memory:\n" + "\n".join(notes[-5:])[:max_chars]


def build_history_contents(
    messages: list[dict],
    new_prompt: str | None,
    audio_bytes: bytes | None,
    memory_context: str = "",
    mime_type: str = "audio/wav",
) -> list:
    contents = []
    if memory_context:
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=memory_context)],
            )
        )
        contents.append(
            types.Content(
                role="model",
                parts=[types.Part.from_text(text="Understood.")],
            )
        )

    for msg in messages[-10:]:
        role = "user" if msg["role"] == "user" else "model"
        if msg.get("content"):
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

    parts = []
    if audio_bytes is not None:
        parts.append(types.Part.from_bytes(data=audio_bytes, mime_type=mime_type))
        parts.append(
            types.Part.from_text(
                text=new_prompt if new_prompt else "Respond to this voice message."
            )
        )
    elif new_prompt:
        parts.append(types.Part.from_text(text=new_prompt))

    if parts:
        contents.append(types.Content(role="user", parts=parts))
    return contents


def generate_with_fallback(client: genai.Client, contents: list) -> tuple[str, str]:
    last_error: Exception | None = None
    config = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION)

    for model_name in MODEL_CHAIN:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text, model_name
        except errors.APIError as exc:
            last_error = exc
            if is_retryable_error(exc):
                continue
            raise
        except Exception as exc:
            last_error = exc
            if is_retryable_error(exc):
                continue
            raise

    raise RuntimeError(f"All models failed. Last error: {last_error}")


def init_threads() -> None:
    if "threads" not in st.session_state or not st.session_state.threads:
        first_id = str(uuid.uuid4())[:8]
        st.session_state.threads = {first_id: {"title": "New chat", "messages": []}}
        st.session_state.active_thread_id = first_id
    if (
        "active_thread_id" not in st.session_state
        or st.session_state.active_thread_id not in st.session_state.threads
    ):
        st.session_state.active_thread_id = next(iter(st.session_state.threads))
    if "voice_turn_counter" not in st.session_state:
        st.session_state.voice_turn_counter = 0


def export_memory_json(threads: dict) -> str:
    serializable = {}
    for tid, t in threads.items():
        serializable[tid] = {
            "title": t.get("title", "Chat"),
            "messages": [
                {
                    "role": m["role"],
                    "content": m.get("content", ""),
                    "model": m.get("model"),
                }
                for m in t.get("messages", [])
            ],
        }
    return json.dumps(serializable, indent=2)


init_threads()

col_logo, col_title = st.columns([1, 5], vertical_alignment="center")
with col_logo:
    st.image(DALTEL_LOGO_URI, width=64)
with col_title:
    st.title("Daltel AI")
    st.caption("Built by Daltel Hub")

api_key = get_api_key()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.image(DALTEL_LOGO_URI, width=56)
    st.subheader("Daltel AI")
    st.caption("Daltel Hub")

    use_cross_chat_memory = st.toggle("Memory", value=True)
    speak_replies = st.toggle("Voice output", value=False)
    show_model_badge = st.toggle("Model tag", value=False)

    if st.button("New chat", use_container_width=True):
        new_id = str(uuid.uuid4())[:8]
        st.session_state.threads[new_id] = {"title": "New chat", "messages": []}
        st.session_state.active_thread_id = new_id
        st.session_state.voice_turn_counter += 1
        st.rerun()

    st.subheader("Chats")
    for tid, thread in list(st.session_state.threads.items()):
        col_open, col_del = st.columns([4, 1])
        label = thread.get("title", "Chat")
        if tid == st.session_state.active_thread_id:
            label = f"* {label}"
        with col_open:
            if st.button(label, key=f"open_{tid}", use_container_width=True):
                st.session_state.active_thread_id = tid
                st.rerun()
        with col_del:
            if st.button("X", key=f"del_{tid}", help="Delete"):
                del st.session_state.threads[tid]
                if not st.session_state.threads:
                    fresh_id = str(uuid.uuid4())[:8]
                    st.session_state.threads[fresh_id] = {"title": "New chat", "messages": []}
                    st.session_state.active_thread_id = fresh_id
                elif st.session_state.active_thread_id == tid:
                    st.session_state.active_thread_id = next(iter(st.session_state.threads))
                st.rerun()

    st.download_button(
        "Export chats",
        data=export_memory_json(st.session_state.threads),
        file_name="daltel-ai-chats.json",
        mime="application/json",
        use_container_width=True,
    )

    if st.button("Clear all chats", use_container_width=True):
        fresh_id = str(uuid.uuid4())[:8]
        st.session_state.threads = {fresh_id: {"title": "New chat", "messages": []}}
        st.session_state.active_thread_id = fresh_id
        st.session_state.voice_turn_counter += 1
        st.rerun()

active_thread = st.session_state.threads[st.session_state.active_thread_id]
messages = active_thread["messages"]

if not messages:
    _, c_mid, _ = st.columns([1, 2, 1])
    with c_mid:
        st.image(DALTEL_LOGO_URI, width=160)


def render_message(message: dict) -> None:
    is_user = message["role"] == "user"
    avatar = None if is_user else DALTEL_LOGO_URI
    with st.chat_message("user" if is_user else "assistant", avatar=avatar):
        if message.get("user_audio"):
            st.audio(message["user_audio"], format="audio/wav")
        if message.get("content"):
            st.markdown(message["content"])
        if message.get("model") and show_model_badge and not is_user:
            st.caption(f"Model: {message['model']}")
        if message.get("reply_audio"):
            st.audio(message["reply_audio"], format="audio/mp3")


for message in messages:
    render_message(message)

voice_input = None
if hasattr(st, "audio_input"):
    voice_input = st.audio_input(
        "Voice input",
        key=f"daltel_voice_{st.session_state.voice_turn_counter}",
        label_visibility="collapsed",
    )

text_prompt = st.chat_input("Ask Daltel AI")

submitted_audio = None
submitted_text = None

if voice_input is not None:
    audio_bytes = voice_input.getvalue()
    current_hash = hash(audio_bytes)
    if audio_bytes and current_hash != st.session_state.get("last_processed_audio_hash"):
        st.session_state.last_processed_audio_hash = current_hash
        submitted_audio = audio_bytes
        submitted_text = text_prompt
elif text_prompt:
    submitted_text = text_prompt

if submitted_text or submitted_audio is not None:
    display_text = submitted_text if submitted_text else "Voice message"
    if active_thread["title"] == "New chat":
        active_thread["title"] = display_text[:32].strip() or "Voice chat"

    user_msg = {
        "role": "user",
        "content": display_text,
        "user_audio": submitted_audio,
    }
    messages.append(user_msg)
    render_message(user_msg)

    memory_context = (
        build_memory_summary(st.session_state.threads, st.session_state.active_thread_id)
        if use_cross_chat_memory
        else ""
    )

    with st.spinner("Thinking..."):
        try:
            client = genai.Client(api_key=api_key)
            contents = build_history_contents(
                messages[:-1],
                new_prompt=submitted_text,
                audio_bytes=submitted_audio,
                memory_context=memory_context,
            )
            reply_text, used_model = generate_with_fallback(client, contents)
        except Exception as exc:
            st.error(f"Could not complete request: {exc}")
            st.stop()

    reply_audio = None
    if speak_replies:
        try:
            reply_audio = text_to_speech_mp3(reply_text)
        except Exception:
            reply_audio = None

    assistant_msg = {
        "role": "assistant",
        "content": reply_text,
        "model": used_model,
        "reply_audio": reply_audio,
    }
    messages.append(assistant_msg)
    render_message(assistant_msg)

    if submitted_audio is not None:
        st.session_state.voice_turn_counter += 1
        st.rerun()








