import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="Daltel AI", page_icon="🤖", layout="centered")
st.title("🤖 Daltel AI")
st.caption("Type or tap the microphone to talk to Daltel AI.")

# Get the secret API key from Streamlit
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API key is missing. Add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

SYSTEM_INSTRUCTION = (
    "You are Daltel AI, a helpful, clear, and versatile AI assistant. "
    "Help users search for information, learn new topics step by step, "
    "and complete work tasks efficiently. Keep explanations practical and easy to read."
)

# Remember chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 🎤 Voice recording button
audio_value = st.audio_input("Record a voice message")

if audio_value:
    audio_bytes = audio_value.read()
    st.session_state.messages.append({"role": "user", "content": "🎤 *(Voice message sent)*"})
    with st.chat_message("user"):
        st.markdown("🎤 *(Voice message sent)*")
        st.audio(audio_bytes, format="audio/wav")

    with st.chat_message("assistant"):
        with st.spinner("Listening and thinking..."):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=[
                        "Listen to this audio and respond helpfully to what the user asked.",
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                    ),
                )
                reply = response.text
            except Exception as e:
                reply = f"Sorry, something went wrong: {e}"
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})

# 💬 Text chat box at the bottom
if prompt := st.chat_input("Ask Daltel AI anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                    ),
                )
                reply = response.text
            except Exception as e:
                reply = f"Sorry, something went wrong: {e}"
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})

