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
    "You are Daltel AI, an intelligent, fast, and articulate assistant. "
    "Deliver clear, structured, natural responses with high signal and zero fluff, "
    "adapting depth to what the user asks. Never mention other AI brands unless "
    "explicitly asked."
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Original Daltel AI emblem: layered prism-ring + core beacon (no third-party marks)
DALTEL_SVG_MARK = """
<svg width="38" height="38" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="daltelRing" x1="3" y1="3" x2="37" y2="37" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#22D3EE"/>
      <stop offset="50%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#A855F7"/>
    </linearGradient>
    <radialGradient id="daltelCore" cx="50%" cy="45%" r="55%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="65%" stop-color="#E0E7FF"/>
      <stop offset="100%" stop-color="#93C5FD"/>
    </radialGradient>
  </defs>
  <rect x="2" y="2" width="36" height="36" rx="12" fill="#0B1020"/>
  <circle cx="20" cy="20" r="11.5" stroke="url(#daltelRing)" stroke-width="2.2" stroke-dasharray="54 14"/>
  <path d="M20 10.5L27.5 20L20 29.5L12.5 20L20 10.5Z" fill="url(#daltelCore)"/>
  <circle cx="20" cy="20" r="3.2" fill="#0B1020"/>
</svg>
"""

# Subtle voice/reply pulse badge used on spoken or active assistant turns
REPLY_WAVE_SVG = """
<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="2" y="6" width="2" height="4" rx="1" fill="#38BDF8"/>
  <rect x="5.3" y="3.5" width="2" height="9" rx="1" fill="#818CF8"/>
  <rect x="8.6" y="2" width="2" height="12" rx="1" fill="#C084FC"/>
  <rect x="12" y="5" width="2" height="6" rx="1" fill="#38BDF8"/>
</svg>
"""

USER_SVG_MARK = """
<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="1" y="1" width="30" height="30" rx="10" fill="#111827" stroke="#334155" stroke-width="1.2"/>
  <circle cx="16" cy="12" r="4.3" fill="#F8FAFC"/>
  <path d="M8.5 25.5C9.9 21.3 12.6 19.2 16 19.2C19.4 19.2 22.1 21.3 23.5 25.5" stroke="#F8FAFC" stroke-width="2.1" stroke-linecap="round"/>
</svg>
"""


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


def build_history_contents(
    messages: list[dict],
    new_prompt: str | None,
    audio_bytes: bytes | None,
    mime_type: str = "audio/wav",
) -> list:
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


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 5.5rem;
    }
    .daltel-brand-bar {
        display: flex;
        align-items: center;
        gap: 13px;
        padding: 14px 18px;
        border: 1px solid rgba(129, 140, 248, 0.28);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 27, 75, 0.88));
        color: #F8FAFC;
        margin-bottom: 18px;
        box-shadow: 0 10px 28px rgba(2, 6, 23, 0.14);
    }
    .daltel-brand-title {
        font-size: 1.38rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }
    .daltel-brand-tag {
        font-size: 0.88rem;
        color: #CBD5E1;
        margin-top: 3px;
    }
    .daltel-pill {
        margin-left: auto;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 5px 11px;
        border-radius: 999px;
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #E0F2FE;
        background: rgba(14, 165, 233, 0.14);
        white-space: nowrap;
    }
    .daltel-hero {
        padding: 24px 22px;
        border-radius: 20px;
        border: 1px solid rgba(129, 140, 248, 0.24);
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.08), rgba(34, 211, 238, 0.04));
        margin-bottom: 14px;
    }
    .daltel-hero h2 {
        margin: 0 0 8px 0;
        font-size: 1.55rem;
        letter-spacing: -0.025em;
    }
    .daltel-hero p {
        margin: 0;
        font-size: 0.99rem;
        line-height: 1.6;
        opacity: 0.9;
    }
    .daltel-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 10px;
        margin-bottom: 18px;
    }
    .daltel-card {
        padding: 15px;
        border-radius: 16px;
        border: 1px solid rgba(148, 163, 184, 0.24);
        background: rgba(15, 23, 42, 0.03);
    }
    .daltel-card-title {
        font-weight: 650;
        font-size: 0.93rem;
        margin-bottom: 4px;
    }
    .daltel-card-desc {
        font-size: 0.84rem;
        opacity: 0.8;
        line-height: 1.48;
    }
    .msg-row {
        display: flex;
        gap: 11px;
        align-items: center;
        margin: 14px 0 6px 0;
    }
    .msg-label {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        opacity: 0.88;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="daltel-brand-bar">
        {DALTEL_SVG_MARK}
        <div>
            <div class="daltel-brand-title">Daltel AI</div>
            <div class="daltel-brand-tag">Adaptive intelligence for instant answers, deep drafting, and natural voice</div>
        </div>
        <div class="daltel-pill">{REPLY_WAVE_SVG} Live Routing</div>
    </div>
    """,
    unsafe_allow_html=True,
)

api_key = get_api_key()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
            {DALTEL_SVG_MARK}
            <div>
                <div style="font-weight:700;font-size:1.08rem;">Daltel AI</div>
                <div style="font-size:0.8rem;opacity:0.75;">Flagship Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Built to think clearly, respond rapidly, converse by voice, and stay "
        "online through automatic multi-model failover."
    )
    speak_replies = st.toggle("Spoken voice replies", value=False)
    show_model_badge = st.toggle("Show active model badge", value=False)
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.voice_turn_counter = st.session_state.get("voice_turn_counter", 0) + 1
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "voice_turn_counter" not in st.session_state:
    st.session_state.voice_turn_counter = 0

if not st.session_state.messages:
    st.markdown(
        """
        <div class="daltel-hero">
            <h2>Where should we start?</h2>
            <p>
                Daltel AI helps you write, solve problems, plan projects, review code,
                and talk naturally with voice—combining crisp reasoning with automatic
                failover so high-traffic spikes never interrupt your flow.
            </p>
        </div>
        <div class="daltel-grid">
            <div class="daltel-card">
                <div class="daltel-card-title">Precision &amp; Speed</div>
                <div class="daltel-card-desc">Structured answers, strategy, and technical help in seconds.</div>
            </div>
            <div class="daltel-card">
                <div class="daltel-card-title">Two-Way Voice</div>
                <div class="daltel-card-desc">Speak directly into your microphone and toggle spoken replies.</div>
            </div>
            <div class="daltel-card">
                <div class="daltel-card-title">Always-On Routing</div>
                <div class="daltel-card-desc">Seamless fallback across fast models when demand surges.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_message(message: dict) -> None:
    is_user = message["role"] == "user"
    mark = USER_SVG_MARK if is_user else DALTEL_SVG_MARK
    label = "You" if is_user else "Daltel AI"
    wave_badge = "" if is_user else f'<span style="display:inline-flex;align-items:center;margin-left:4px;">{REPLY_WAVE_SVG}</span>'
    st.markdown(
        f"""
        <div class="msg-row">
            <div style="flex-shrink:0;">{mark}</div>
            <div class="msg-label">{label}{wave_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if message.get("user_audio"):
        st.audio(message["user_audio"], format="audio/wav")
    if message.get("content"):
        st.markdown(message["content"])
    if message.get("model") and show_model_badge and not is_user:
        st.caption(f"Model: `{message['model']}`")
    if message.get("reply_audio"):
        st.audio(message["reply_audio"], format="audio/mp3")


for message in st.session_state.messages:
    render_message(message)

voice_input = None
if hasattr(st, "audio_input"):
    voice_input = st.audio_input(
        "Voice input",
        key=f"daltel_voice_{st.session_state.voice_turn_counter}",
        label_visibility="collapsed",
    )

text_prompt = st.chat_input("Ask Daltel AI anything...")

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
    user_msg = {
        "role": "user",
        "content": display_text,
        "user_audio": submitted_audio,
    }
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.spinner("Thinking..."):
        try:
            client = genai.Client(api_key=api_key)
            contents = build_history_contents(
                st.session_state.messages[:-1],
                new_prompt=submitted_text,
                audio_bytes=submitted_audio,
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
    st.session_state.messages.append(assistant_msg)
    render_message(assistant_msg)

    if submitted_audio is not None:
        st.session_state.voice_turn_counter += 1
        st.rerun()







