import io
import os
import re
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
    "You are Daltel AI, a fast, intelligent, and helpful assistant similar to "
    "Gemini and ChatGPT. Be clear, well-structured, natural, and concise unless "
    "the user asks for depth."
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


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


def build_history_contents(messages: list[dict], new_prompt: str | None, audio_bytes: bytes | None, mime_type: str = "audio/wav") -> list:
    contents = []
    for msg in messages[-8:]:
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
                text=new_prompt
                if new_prompt
                else "Listen to this voice message and respond naturally and helpfully."
            )
        )
    elif new_prompt:
        parts.append(types.Part.from_text(text=new_prompt))

    if parts:
        contents.append(types.Content(role="user", parts=parts))
    return contents


def generate_with_fallback(client: genai.Client, contents: list) -> str:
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
                return text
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


st.markdown(
    """
    <style>
    .daltel-header {
        padding: 0.4rem 0 0.8rem 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 1rem;
    }
    .daltel-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .daltel-sub {
        color: rgba(128, 128, 128, 0.95);
        font-size: 0.95rem;
        margin-top: 0.25rem;
    }
    </style>
    <div class="daltel-header">
        <div class="daltel-title">Daltel AI</div>
        <div class="daltel-sub">Your personal AI workspace for chat, voice input, and spoken answers.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

api_key = get_api_key()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.markdown("### Daltel AI")
    st.caption("Conversational assistant with automatic model failover.")
    speak_replies = st.toggle("Speak replies aloud", value=False)
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.voice_turn_counter = st.session_state.get("voice_turn_counter", 0) + 1
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "voice_turn_counter" not in st.session_state:
    st.session_state.voice_turn_counter = 0

if not st.session_state.messages:
    st.markdown(
        "### Welcome to Daltel AI\n"
        "Ask anything by typing below, or record a voice note to talk hands-free."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("user_audio"):
            st.audio(message["user_audio"], format="audio/wav")
        if message.get("content"):
            st.markdown(message["content"])
        if message.get("reply_audio"):
            st.audio(message["reply_audio"], format="audio/mp3")

voice_input = None
if hasattr(st, "audio_input"):
    voice_input = st.audio_input(
        "Voice input",
        key=f"daltel_voice_{st.session_state.voice_turn_counter}",
    )

text_prompt = st.chat_input("Ask Daltel AI...")

submitted_audio = None
submitted_text = None

if voice_input is not None:
    audio_bytes = voice_input.getvalue()
    last_audio_hash = st.session_state.get("last_processed_audio_hash")
    current_hash = hash(audio_bytes)
    if audio_bytes and current_hash != last_audio_hash:
        st.session_state.last_processed_audio_hash = current_hash
        submitted_audio = audio_bytes
        submitted_text = text_prompt

elif text_prompt:
    submitted_text = text_prompt

if submitted_text or submitted_audio is not None:
    display_text = submitted_text if submitted_text else "Voice message"
    st.session_state.messages.append(
        {
            "role": "user",
            "content": display_text,
            "user_audio": submitted_audio,
        }
    )

    with st.chat_message("user"):
        if submitted_audio is not None:
            st.audio(submitted_audio, format="audio/wav")
        if submitted_text:
            st.markdown(submitted_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                client = genai.Client(api_key=api_key)
                contents = build_history_contents(
                    st.session_state.messages[:-1],
                    new_prompt=submitted_text,
                    audio_bytes=submitted_audio,
                )
                reply_text = generate_with_fallback(client, contents)
            except Exception as exc:
                st.error(f"Could not complete request: {exc}")
                st.stop()

        st.markdown(reply_text)

        reply_audio = None
        if speak_replies:
            try:
                reply_audio = text_to_speech_mp3(reply_text)
            except Exception:
                reply_audio = None
            if reply_audio:
                st.audio(reply_audio, format="audio/mp3")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "reply_audio": reply_audio,
        }
    )
    if submitted_audio is not None:
        st.session_state.voice_turn_counter += 1
        st.rerun()






