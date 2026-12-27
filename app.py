import io
import os
import random
import streamlit as st
from gtts import gTTS
from google import genai
from google.genai import types

# 1. Branding & Page Setup
AI_AVATAR = "logo.png" if os.path.exists("logo.png") else ":material/auto_awesome:"
USER_AVATAR = ":material/person:"
PAGE_ICON = "logo.png" if os.path.exists("logo.png") else "✨"

st.set_page_config(page_title="Daltel AI", page_icon=PAGE_ICON, layout="centered")
st.title("✨ Daltel AI")
st.subheader("Your 24/7 Smart Assistant for Work, Learning & Everyday Tasks")
st.info(
    "Welcome to **Daltel AI**. Works on phones, laptops, tablets, and desktops. "
    "Ask by text or voice, share a screenshot or camera snapshot, or generate images."
)

if os.path.exists("logo.png"):
    try:
        st.logo("logo.png")
    except Exception:
        pass

# 2. API Key
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

TEXT_MODEL = "gemini-3.8-flash"
IMAGE_MODEL = "gemini-3.1-flash-lite-image"
SYSTEM_INSTRUCTION = (
    "You are Daltel AI, a clear, practical assistant for learning, work, and everyday tasks. "
    "Keep responses helpful and easy to read."
)

# 3. Verification Gate (App-level CAPTCHA + Optional Subscriber Pass)
if "verified_human" not in st.session_state:
    st.session_state.verified_human = False
if "captcha_q" not in st.session_state:
    a = random.randint(2, 9)
    b = random.randint(1, 9)
    st.session_state.captcha_q = (a, b, a + b)

if not st.session_state.verified_human:
    a, b, answer = st.session_state.captcha_q
    st.markdown("### Quick Verification")
    st.caption("Complete this check before opening Daltel AI.")

    with st.form("captcha_form"):
        user_answer = st.number_input(f"What is {a} + {b}?", step=1, value=0)
        pass_code = st.text_input("Subscriber pass code (optional for free preview)", type="password")
        submitted = st.form_submit_button("Verify & Enter Daltel AI", type="primary")

    if submitted:
        required_pass = st.secrets.get("SUBSCRIBER_PASSCODE", "")
        pass_ok = (not required_pass) or (pass_code == required_pass) or (pass_code == "")
        st.session_state.is_pro_member = bool(required_pass and pass_code == required_pass)

        if int(user_answer) == answer and pass_ok:
            st.session_state.verified_human = True
            st.rerun()
        else:
            st.error("Verification failed. Try again.")
            a = random.randint(2, 9)
            b = random.randint(1, 9)
            st.session_state.captcha_q = (a, b, a + b)
    st.stop()

# 4. Sidebar Controls (Voice Replies + Reset)
with st.sidebar:
    st.markdown("### Daltel AI Controls")
    speak_replies = st.toggle("Spoken voice replies (Free TTS)", value=True)
    voice_lang = st.selectbox("Voice language", ["en", "sw", "fr", "es"], index=0)
    if st.button("New captcha / Lock app"):
        st.session_state.verified_human = False
        a = random.randint(2, 9)
        b = random.randint(1, 9)
        st.session_state.captcha_q = (a, b, a + b)
        st.rerun()
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()


def text_to_speech_mp3(text: str, lang: str = "en") -> bytes | None:
    clean_text = (text or "").strip()
    if not clean_text:
        return None
    # Limit spoken length so audio stays fast on mobile connections
    clipped = clean_text[:900]
    try:
        buf = io.BytesIO()
        gTTS(text=clipped, lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def ask_gemini(contents) -> str:
    resp = client.models.generate_content(
        model=TEXT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    )
    return resp.text or "No response returned."


# 5. Chat History State
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = AI_AVATAR if msg["role"] == "assistant" else USER_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("text"):
            st.markdown(msg["text"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")
        if msg.get("image"):
            st.image(msg["image"], width="stretch")
        if msg.get("tts_mp3"):
            st.audio(msg["tts_mp3"], format="audio/mp3")


def handle_assistant_reply(contents, play_voice: bool = False):
    with st.chat_message("assistant", avatar=AI_AVATAR):
        with st.spinner("Daltel AI is thinking..."):
            try:
                reply = ask_gemini(contents)
            except Exception as exc:
                reply = f"Temporary issue: {exc}"
            st.markdown(reply)

            tts_bytes = None
            if (speak_replies or play_voice) and not reply.startswith("Temporary issue:"):
                tts_bytes = text_to_speech_mp3(reply, lang=voice_lang)
                if tts_bytes:
                    st.audio(tts_bytes, format="audio/mp3")

    st.session_state.messages.append({
        "role": "assistant",
        "text": reply,
        "tts_mp3": tts_bytes,
    })


# 6. Modes
mode = st.radio(
    "Choose mode",
    ["Chat & Voice", "Screen / Camera Check", "Create Image"],
    horizontal=True,
)

if mode == "Chat & Voice":
    audio_input = st.audio_input("Record a voice message")
    if audio_input is not None:
        audio_bytes = audio_input.getvalue()
        st.session_state.messages.append({
            "role": "user",
            "text": "🎤 Voice message",
            "audio": audio_bytes,
        })
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown("🎤 Voice message")
            st.audio(audio_bytes, format="audio/wav")

        handle_assistant_reply(
            [
                "Listen to this voice message and respond clearly.",
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            ],
            play_voice=True,
        )

    if prompt := st.chat_input("Ask Daltel AI anything..."):
        st.session_state.messages.append({"role": "user", "text": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)
        handle_assistant_reply(prompt, play_voice=False)

elif mode == "Screen / Camera Check":
    col1, col2 = st.columns(2)
    with col1:
        uploaded_screen = st.file_uploader("Upload a screenshot", type=["png", "jpg", "jpeg", "webp"])
    with col2:
        camera_snap = st.camera_input("Or capture a frame")

    question = st.text_input(
        "What should Daltel AI check?",
        value="Explain what is on this screen and give the next step.",
    )
    source = uploaded_screen or camera_snap

    if st.button("Analyze Screen / Frame", type="primary") and source is not None:
        img_bytes = source.getvalue()
        mime = source.type or "image/jpeg"
        st.session_state.messages.append({"role": "user", "text": question, "image": img_bytes})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(question)
            st.image(img_bytes, width="stretch")

        handle_assistant_reply(
            [
                question,
                types.Part.from_bytes(data=img_bytes, mime_type=mime),
            ],
            play_voice=False,
        )

else:
    st.caption("Note: Image generation uses gemini-3.1-flash-lite-image and may require billing enabled on your API project.")
    img_prompt = st.text_area("Describe the image you want Daltel AI to create")
    aspect = st.selectbox("Aspect ratio", ["1:1", "9:16", "16:9", "3:4", "4:3"])

    if st.button("Generate Image", type="primary") and img_prompt.strip():
        st.session_state.messages.append({"role": "user", "text": f"🎨 {img_prompt}"})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(f"🎨 {img_prompt}")

        with st.chat_message("assistant", avatar=AI_AVATAR):
            with st.spinner("Generating image..."):
                try:
                    resp = client.models.generate_content(
                        model=IMAGE_MODEL,
                        contents=img_prompt,
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE"],
                            image_config=types.ImageConfig(aspect_ratio=aspect),
                        ),
                    )
                    img_bytes = None
                    for cand in resp.candidates or []:
                        for part in cand.content.parts or []:
                            inline = getattr(part, "inline_data", None)
                            if inline and inline.data:
                                img_bytes = inline.data
                                break
                    if img_bytes:
                        st.image(img_bytes, width="stretch")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "text": "Generated image:",
                            "image": img_bytes,
                        })
                    else:
                        st.warning("No image came back. Try a clearer prompt.")
                except Exception as exc:
                    st.error(f"Image generation error: {exc}")



