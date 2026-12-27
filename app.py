import streamlit as st
from google import genai
from google.genai import types

# 1. Branding & Page Setup
st.set_page_config(page_title="Daltel AI", page_icon="🤖", layout="centered")
st.title("🤖 Daltel AI")
st.caption("Ask by text or voice, share a screenshot/camera frame, or generate images.")

# Optional brand banner/logo (drop a logo.png in your repo if you want it shown)
try:
    st.logo("logo.png")
except Exception:
    pass

# 2. API Key
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API key is missing. Add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

TEXT_MODEL = "gemini-3.8-flash"  # Current Flash model in Gemini API
IMAGE_MODEL = "gemini-3.1-flash-lite-image"  # Fast, cost-effective image model

SYSTEM_INSTRUCTION = (
    "You are Daltel AI, a clear, practical assistant for learning, work, and everyday tasks. "
    "Respond concisely and helpfully."
)

# 3. Mode Selector
mode = st.radio(
    "Choose mode",
    ["Chat & Voice", "Screen / Camera Check", "Create Image"],
    horizontal=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("text"):
            st.markdown(msg["text"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")
        if msg.get("image"):
            st.image(msg["image"], use_container_width=True)


def run_gemini(contents):
    return client.models.generate_content(
        model=TEXT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    ).text


# 4. Mode A: Voice + Text Chat
if mode == "Chat & Voice":
    audio_file = st.audio_input("Record a voice message")
    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        st.session_state.messages.append({"role": "user", "text": "🎤 Voice message", "audio": audio_bytes})
        with st.chat_message("user"):
            st.markdown("🎤 Voice message")
            st.audio(audio_bytes, format="audio/wav")

        with st.chat_message("assistant"):
            with st.spinner("Listening..."):
                try:
                    reply = run_gemini([
                        "Listen and answer the user's request clearly.",
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                    ])
                except Exception as e:
                    reply = f"Temporary error ({e}). Try again in a moment."
                st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "text": reply})

    if prompt := st.chat_input("Ask Daltel AI anything..."):
        st.session_state.messages.append({"role": "user", "text": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = run_gemini(prompt)
                except Exception as e:
                    reply = f"Temporary error ({e}). Try again in a moment."
                st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "text": reply})

# 5. Mode B: Screenshot Upload or Camera Snapshot (Streamlit-safe "live screen" alternative)
elif mode == "Screen / Camera Check":
    col1, col2 = st.columns(2)
    with col1:
        uploaded_screen = st.file_uploader("Upload a screenshot", type=["png", "jpg", "jpeg", "webp"])
    with col2:
        camera_snap = st.camera_input("Or take a live snapshot")

    question = st.text_input("What should Daltel AI check?", value="Explain what is on this screen and any next step.")
    source_file = uploaded_screen or camera_snap

    if st.button("Analyze Screen / Frame", type="primary") and source_file is not None:
        img_bytes = source_file.getvalue()
        mime = source_file.type or "image/jpeg"
        st.session_state.messages.append({"role": "user", "text": question, "image": img_bytes})
        with st.chat_message("user"):
            st.markdown(question)
            st.image(img_bytes, use_container_width=True)

        with st.chat_message("assistant"):
            with st.spinner("Inspecting..."):
                try:
                    reply = run_gemini([
                        question,
                        types.Part.from_bytes(data=img_bytes, mime_type=mime),
                    ])
                except Exception as e:
                    reply = f"Temporary error ({e}). Try again in a moment."
                st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "text": reply})

# 6. Mode C: Image Generation
else:
    img_prompt = st.text_area("Describe the image you want Daltel AI to create")
    aspect = st.selectbox("Aspect ratio", ["1:1", "9:16", "16:9"])

    if st.button("Generate Image", type="primary") and img_prompt.strip():
        st.session_state.messages.append({"role": "user", "text": f"🎨 {img_prompt}"})
        with st.chat_message("user"):
            st.markdown(f"🎨 {img_prompt}")

        with st.chat_message("assistant"):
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
                            if getattr(part, "inline_data", None) and part.inline_data.data:
                                img_bytes = part.inline_data.data
                                break
                    if img_bytes:
                        st.image(img_bytes, use_container_width=True)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "text": "Here is your generated image:",
                            "image": img_bytes,
                        })
                    else:
                        st.warning("No image was returned. Try rephrasing your prompt.")
                except Exception as e:
                    st.error(f"Image generation error: {e}")


