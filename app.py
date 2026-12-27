import base64
import io
import json
import os
import re
import textwrap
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
    "You are Daltel AI, built by Daltel Hub. Respond clearly, naturally, and thoroughly."
)

DEPTH_INSTRUCTIONS = {
    "Detailed": (
        "Provide thorough, well-structured explanations. When a user introduces a topic, "
        "break it down into clear sections: overview, key subtopics, practical tools or "
        "practice steps, common pitfalls, and next steps."
    ),
    "Deep Dive": (
        "Act as a senior mentor. Give an exhaustive, structured breakdown with subtopics, "
        "architecture or concepts, real-world examples, a study or execution order, and "
        "follow-up exercises."
    ),
    "Concise": "Keep responses brief and direct.",
}

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

WATERMARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="260" height="160" viewBox="0 0 260 160">'
    '<g transform="rotate(-18 130 80)" fill="#93C5FD" fill-opacity="0.06" '
    'font-family="system-ui, -apple-system, sans-serif" font-size="22" font-weight="700" letter-spacing="4">'
    '<text x="18" y="62">DALTEL AI</text>'
    '<text x="78" y="132">DALTEL AI</text>'
    '</g>'
    '</svg>'
)
WATERMARK_URI = "data:image/svg+xml;base64," + base64.b64encode(
    WATERMARK_SVG.encode("utf-8")
).decode("ascii")

MIC_BADGE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none">'
    '<rect x="9" y="3" width="6" height="11" rx="3" fill="#38BDF8"/>'
    '<path d="M5.5 11.5C5.5 15.1 8.4 18 12 18C15.6 18 18.5 15.1 18.5 11.5" '
    'stroke="#93C5FD" stroke-width="2" stroke-linecap="round"/>'
    '<line x1="12" y1="18" x2="12" y2="21.5" stroke="#93C5FD" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    cleaned = textwrap.dedent(html).strip()
    cleaned = re.sub(r">\s+<", "><", cleaned)
    st.markdown(cleaned, unsafe_allow_html=True)


def get_api_key() -> str:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
        return str(st.secrets["GEMINI_API_KEY"]).strip()
    return os.getenv("GEMINI_API_KEY", "").strip()


def clean_for_speech(text: str, max_chars: int = 500) -> str:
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


def generate_with_fallback(
    client: genai.Client,
    contents: list,
    depth_mode: str = "Detailed",
) -> tuple[str, str]:
    last_error: Exception | None = None
    instruction = f"{SYSTEM_INSTRUCTION} {DEPTH_INSTRUCTIONS.get(depth_mode, DEPTH_INSTRUCTIONS['Detailed'])}"
    config = types.GenerateContentConfig(system_instruction=instruction)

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

render_html(
    f"""
    <style>
    .stApp {{
        background-color: #07132b;
        background-image:
            url("{WATERMARK_URI}"),
            radial-gradient(circle at 20% 0%, rgba(37, 99, 235, 0.36), transparent 55%),
            radial-gradient(circle at 85% 15%, rgba(14, 165, 233, 0.22), transparent 50%),
            linear-gradient(180deg, #07132b 0%, #091d42 55%, #061024 100%);
        background-repeat: repeat, no-repeat, no-repeat, no-repeat;
        background-size: 260px 160px, cover, cover, cover;
        color: #f1f5f9;
    }}
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 6.5rem;
    }}
    .daltel-top-bar {{
        position: sticky;
        top: 0.25rem;
        z-index: 20;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 18px;
        margin-bottom: 18px;
        border-radius: 16px;
        background: rgba(7, 24, 58, 0.88);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(96, 165, 250, 0.28);
    }}
    .daltel-top-title {{
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #eff6ff;
    }}
    .daltel-top-sub {{
        font-size: 0.78rem;
        color: #93c5fd;
    }}
    .daltel-mic-chip {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 10px;
        border-radius: 999px;
        background: rgba(15, 44, 96, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #e0f2fe;
        font-size: 0.76rem;
        font-weight: 600;
        margin-bottom: 6px;
    }}
    [data-testid="stChatMessageAvatarAssistant"],
    [data-testid="stChatMessageAvatarUser"] {{
        display: none !important;
    }}
    [data-testid="stChatMessage"] {{
        background: rgba(11, 34, 77, 0.65);
        border: 1px solid rgba(96, 165, 250, 0.18);
        border-radius: 14px;
        padding: 10px 14px;
    }}
    [data-testid="stAudioInput"] {{
        background: rgba(9, 29, 66, 0.78);
        border: 1px solid rgba(96, 165, 250, 0.28);
        border-radius: 14px;
        padding: 6px 10px;
    }}
    </style>
    """
)

render_html(
    """
    <div class="daltel-top-bar">
        <div>
            <div class="daltel-top-title">Daltel AI</div>
            <div class="daltel-top-sub">Daltel Hub</div>
        </div>
    </div>
    """
)

api_key = get_api_key()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.subheader("Daltel AI")
    st.caption("Daltel Hub")

    depth_mode = st.selectbox("Depth", ["Detailed", "Deep Dive", "Concise"], index=0)
    use_cross_chat_memory = st.toggle("Memory", value=True)
    speak_replies = st.toggle("Voice output", value=True)
    autoplay_latest = st.toggle("Autoplay reply", value=True)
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


def render_message(message: dict, autoplay: bool = False) -> None:
    role = "user" if message["role"] == "user" else "assistant"
    with st.chat_message(role):
        if message.get("user_audio"):
            st.audio(message["user_audio"], format="audio/wav")
        if message.get("content"):
            st.markdown(message["content"])
        if message.get("model") and show_model_badge and role == "assistant":
            st.caption(f"Model: {message['model']}")
        if message.get("reply_audio"):
            st.audio(message["reply_audio"], format="audio/mp3", autoplay=autoplay)


last_idx = len(messages) - 1
for idx, message in enumerate(messages):
    is_latest_assistant = (idx == last_idx) and (message["role"] == "assistant")
    should_play = is_latest_assistant and bool(message.get("should_autoplay"))
    render_message(message, autoplay=should_play)
    if should_play:
        message["should_autoplay"] = False

voice_input = None
if hasattr(st, "audio_input"):
    render_html(f'<div class="daltel-mic-chip">{MIC_BADGE_SVG}<span>Voice</span></div>')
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
    is_voice_turn = submitted_audio is not None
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
            reply_text, used_model = generate_with_fallback(
                client,
                contents,
                depth_mode=depth_mode,
            )
        except Exception as exc:
            st.error(f"Could not complete request: {exc}")
            st.stop()

    reply_audio = None
    should_speak = speak_replies or is_voice_turn
    if should_speak:
        try:
            reply_audio = text_to_speech_mp3(reply_text)
        except Exception:
            reply_audio = None

    assistant_msg = {
        "role": "assistant",
        "content": reply_text,
        "model": used_model,
        "reply_audio": reply_audio,
        "should_autoplay": bool(reply_audio and (autoplay_latest or is_voice_turn)),
    }
    messages.append(assistant_msg)
    st.rerun()









