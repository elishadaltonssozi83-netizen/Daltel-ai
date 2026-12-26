import streamlit as st
from google import genai
from google.genai import types

# Page setup
st.set_page_config(page_title="My AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 My AI Assistant")
st.caption("Ask me to search, explain, learn, or help you finish tasks.")

# Get the secret API key from Streamlit
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API key is missing. Add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# Custom instructions so your AI is helpful for searching, learning, and work
SYSTEM_INSTRUCTION = (
    "You are a helpful, clear, and versatile AI assistant. "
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

# Chat input box at the bottom
if prompt := st.chat_input("Ask me anything..."):
    # Save and show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI reply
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

    # Save AI reply
    st.session_state.messages.append({"role": "assistant", "content": reply})
