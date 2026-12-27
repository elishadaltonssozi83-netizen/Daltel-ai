import io
import os
import re
import streamlit as st
from gtts import gTTS
from google import genai
from google.genai import errors

st.set_page_config(
    page_title="Daltel AI",
    page_icon="⚡",
    layout="centered",
)

MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

SYSTEM_INSTRUCTION = (
    "You are Daltel AI, a fast, clear, and helpful assistant. "
    "Keep answers concise and direct unless asked for detail."
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def get_api_key() -> str:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def clean_for_speech(text: str, max_chars: int = 250) -> str:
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


def build_contents(messages: list[dict], new_prompt: str) -> list[str]:
    lines = [f"System: {SYSTEM_INSTRUCTION}"]
    for msg in messages[-8:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    lines.append(f"User: {new_prompt}")
    return ["\n".join(lines)]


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


def generate_with_fallback(client: genai.Client, contents: list[str]) -> tuple[str, str]:
    last_error: Exception | None = None

    for model_name in MODEL_CHAIN:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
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


st.title("Daltel AI")
st.caption("Fast chat assistant with automatic Gemini fallback")

api_key = get_api_key()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.subheader("Controls")
    speak_replies = st.toggle("Speak replies aloud (gTTS)", value=False)
    show_model_used = st.toggle("Show active model badge", value=True)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("model") and show_model_used and message["role"] == "assistant":
            st.caption(f"Model: `{message['model']}`")
        if message.get("audio"):
            st.audio(message["audio"], format="audio/mp3")

prompt = st.chat_input("Message Daltel AI...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                client = get_client(api_key)
                contents = build_contents(st.session_state.messages[:-1], prompt)
                reply_text, used_model = generate_with_fallback(client, contents)
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.stop()

        st.markdown(reply_text)
        if show_model_used:
            st.caption(f"Model: `{used_model}`")

        audio_bytes = None
        if speak_replies:
            with st.spinner("Preparing voice..."):
                try:
                    audio_bytes = text_to_speech_mp3(reply_text)
                except Exception:
                    audio_bytes = None
            if audio_bytes:
                st.audio(audio_bytes, format="audio/mp3")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "model": used_model,
            "audio": audio_bytes,
        }
    )





