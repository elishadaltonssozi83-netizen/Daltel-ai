import io
import os
import streamlit as st
from gtts import gTTS
from google import genai
from google.genai import types

# 1. Branding & Page Setup
AI_AVATAR = "logo.png" if os.path.exists("logo.png") else ":material/auto_awesome:"
USER_AVATAR = ":material/person:"
PAGE_ICON = "logo.png" if os.path.exists("logo.png") else "✨"

st.set_page_config(page_title="Daltel AI", page_icon=PAGE_ICON, layout="centered")

if os.path.exists("logo.png"):
    try:
        st.logo("logo.png")
    except Exception:
        pass

# 2. Cached Gemini Client (Faster replies)
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()


@st.cache_resource
def get_gemini_client(key: str):
    return genai.Client(api_key=key)


client = get_gemini_client(api_key)

TEXT_MODEL = "gemini-3.8-flash"
SYSTEM_INSTRUCTION = (
    "You are Daltel AI, a fast, intelligent, and practical AI assistant. "
    "Give clear, direct, well-structured answers."
)

# 3. Clean Sidebar Controls
with st.sidebar:
    st.markdown("### Daltel AI")
    speak_replies = st.toggle("Speak text replies aloud", value=False)
    voice_lang = st.selectbox("Voice language", ["en", "sw", "fr", "es"], index=0)
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def text_to_speech_mp3(text: str, lang: str = "en") -> bytes | None:
    clean_text = (text or "").replace("*", "").replace("#", "").strip()
    if not clean_text:
        return None
    # Shorter clip keeps voice replies fast
    clipped = clean_text[:500]
    try:
        buf = io.BytesIO()
        gTTS(text=clipped, lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def stream_gemini(contents):
    response_stream = client.models.generate_content_stream(
        model=TEXT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    )
    for chunk in response_stream:
        if chunk.text:
            yield chunk.text


def handle_assistant_reply(contents, play_voice: bool = False):
    with st.chat_message("assistant", avatar=AI_AVATAR):
        try:
            reply = st.write_stream(stream_gemini(contents))
        except Exception as exc:
            reply = f"Temporary issue: {exc}"
            st.error(reply)

        tts_bytes = None
        if (speak_replies or play_voice) and not reply.startswith("Temporary issue:"):
            with st.spinner("Preparing voice reply..."):
                tts_bytes = text_to_speech_mp3(reply, lang=voice_lang)
            if tts_bytes:
                st.audio(tts_bytes, format="audio/mp3", autoplay=play_voice)

    st.session_state.messages.append({
        "role": "assistant",
        "text": reply,
        "tts_mp3": tts_bytes,
    })


# 4. Session State & Welcome Header
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
        <div style="text-align: center; padding: 2.5rem 1rem 1.5rem 1rem;">
            <h1 style="margin-bottom: 0.35rem;">Daltel AI</h1>
            <p style="font-size: 1.15rem; opacity: 0.78; margin-top: 0;">
                How can I help you today?
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown("### Daltel AI")

# 5. Chat History
for msg in st.session_state.messages:
    avatar = AI_AVATAR if msg["role"] == "assistant" else USER_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("text"):
            st.markdown(msg["text"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")
        if msg.get("tts_mp3"):
            st.audio(msg["tts_mp3"], format="audio/mp3")

# 6. Voice & Text Input
audio_input = st.audio_input("Tap to speak")
if audio_input is not None:
    audio_bytes = audio_input.getvalue()
    # Prevent duplicate processing of the exact same recording on rerun
    audio_id = hash(audio_bytes)
    if st.session_state.get("last_audio_id") != audio_id:
        st.session_state.last_audio_id = audio_id
        st.session_state.messages.append({
            "role": "user",
            "text": "Voice message",
            "audio": audio_bytes,
        })
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown("Voice message")
            st.audio(audio_bytes, format="audio/wav")

        handle_assistant_reply(
            [
                "Listen to this voice message and respond clearly and concisely.",
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            ],
            play_voice=True,
        )

if prompt := st.chat_input("Message Daltel AI"):
    st.session_state.messages.append({"role": "user", "text": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    handle_assistant_reply(prompt, play_voice=False)




