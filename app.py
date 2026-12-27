import base64
import io
import json
import os
import re
import textwrap
import urllib.error
import urllib.parse
import urllib.request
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
    "You are Daltel AI. Respond clearly, naturally, and thoroughly. "
    "Format topics with clear Markdown headings (##, ###), bold key terms, "
    "and short scannable paragraphs."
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
    '<g transform="rotate(-18 130 80)" fill="#ffffff" fill-opacity="0.035" '
    'font-family="system-ui, -apple-system, sans-serif" font-size="22" font-weight="700" letter-spacing="4">'
    '<text x="18" y="62">DALTEL AI</text>'
    '<text x="78" y="132">DALTEL AI</text>'
    '</g>'
    '</svg>'
)
WATERMARK_URI = "data:image/svg+xml;base64," + base64.b64encode(
    WATERMARK_SVG.encode("utf-8")
).decode("ascii")

DALTEL_SYMBOL_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">'
    '<circle cx="80" cy="80" r="72" fill="#0d0d0d" stroke="#e5e5e5" stroke-width="5"/>'
    '<circle cx="80" cy="80" r="44" fill="none" stroke="#ffffff" stroke-width="8" '
    'stroke-dasharray="215 48" stroke-linecap="round" transform="rotate(-40 80 80)"/>'
    '<path d="M62 56H84C100 56 111 66 111 80C111 94 100 104 84 104H62V56Z" '
    'fill="none" stroke="#d4d4d8" stroke-width="7" stroke-linejoin="round"/>'
    '<circle cx="78" cy="80" r="7" fill="#ffffff"/>'
    '</svg>'
)
DALTEL_SYMBOL_URI = "data:image/svg+xml;base64," + base64.b64encode(
    DALTEL_SYMBOL_SVG.encode("utf-8")
).decode("ascii")

DALTEL_INLINE_SYMBOL = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 160 160">'
    '<circle cx="80" cy="80" r="72" fill="#0d0d0d" stroke="#e5e5e5" stroke-width="6"/>'
    '<circle cx="80" cy="80" r="44" fill="none" stroke="#ffffff" stroke-width="9" '
    'stroke-dasharray="215 48" stroke-linecap="round" transform="rotate(-40 80 80)"/>'
    '<path d="M62 56H84C100 56 111 66 111 80C111 94 100 104 84 104H62V56Z" '
    'fill="none" stroke="#d4d4d8" stroke-width="8" stroke-linejoin="round"/>'
    '<circle cx="78" cy="80" r="7" fill="#ffffff"/>'
    '</svg>'
)


def render_html(html: str) -> None:
    cleaned = textwrap.dedent(html).strip()
    cleaned = re.sub(r">\s+<", "><", cleaned)
    st.markdown(cleaned, unsafe_allow_html=True)


def get_secret_value(name: str, default: str = "") -> str:
    try:
        if name in st.secrets and st.secrets[name]:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


def get_storage_config() -> tuple[str, str, str]:
    url = get_secret_value("SUPABASE_URL").rstrip("/")
    key = get_secret_value("SUPABASE_KEY")
    bucket = get_secret_value("SUPABASE_BUCKET", "daltel-uploads")
    return url, key, bucket


def storage_enabled() -> bool:
    url, key, _ = get_storage_config()
    return bool(url and key)


def serialize_threads(threads: dict) -> dict:
    out = {}
    for tid, t in threads.items():
        out[tid] = {
            "title": t.get("title", "Chat"),
            "messages": [
                {
                    "role": m["role"],
                    "content": m.get("content", ""),
                    "model": m.get("model"),
                    "image_url": m.get("image_url"),
                    "photo_urls": m.get("photo_urls") or [],
                }
                for m in t.get("messages", [])
            ],
        }
    return out


def export_memory_json(threads: dict) -> str:
    return json.dumps(serialize_threads(threads), indent=2)


def upload_image_to_storage(image_bytes: bytes, mime_type: str, thread_id: str) -> str | None:
    url, key, bucket = get_storage_config()
    if not (url and key):
        return None
    ext = "png" if "png" in mime_type else "webp" if "webp" in mime_type else "jpg"
    object_path = f"{thread_id}/{uuid.uuid4().hex}.{ext}"
    endpoint = f"{url}/storage/v1/object/{urllib.parse.quote(bucket)}/{urllib.parse.quote(object_path)}"
    req = urllib.request.Request(
        endpoint,
        data=image_bytes,
        method="POST",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": mime_type or "image/jpeg",
            "x-upsert": "true",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20):
            return f"{url}/storage/v1/object/public/{bucket}/{object_path}"
    except Exception:
        return None


def sync_thread_to_db(thread_id: str, thread: dict) -> None:
    url, key, _ = get_storage_config()
    if not (url and key):
        return
    payload = [
        {
            "thread_id": thread_id,
            "title": thread.get("title", "Chat"),
            "messages": serialize_threads({thread_id: thread})[thread_id]["messages"],
        }
    ]
    endpoint = f"{url}/rest/v1/daltel_chats?on_conflict=thread_id"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def delete_thread_from_db(thread_id: str) -> None:
    url, key, _ = get_storage_config()
    if not (url and key):
        return
    q = urllib.parse.quote(f"eq.{thread_id}")
    endpoint = f"{url}/rest/v1/daltel_chats?thread_id={q}"
    req = urllib.request.Request(
        endpoint,
        method="DELETE",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def load_threads_from_db() -> dict:
    url, key, _ = get_storage_config()
    if not (url and key):
        return {}
    endpoint = f"{url}/rest/v1/daltel_chats?select=thread_id,title,messages"
    req = urllib.request.Request(
        endpoint,
        method="GET",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        loaded = {}
        for row in rows:
            tid = row.get("thread_id")
            if tid:
                loaded[tid] = {
                    "title": row.get("title", "Chat"),
                    "messages": row.get("messages") or [],
                }
        return loaded
    except Exception:
        return {}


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


def fetch_reference_photos(query: str, limit: int = 4) -> list[str]:
    _ = (query, limit)
    return []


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
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
    memory_context: str = "",
    audio_mime: str = "audio/wav",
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
    if image_bytes is not None:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
    if audio_bytes is not None:
        parts.append(types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime))
        parts.append(
            types.Part.from_text(
                text=new_prompt if new_prompt else "Respond to this voice message."
            )
        )
    elif new_prompt:
        parts.append(types.Part.from_text(text=new_prompt))
    elif image_bytes is not None:
        parts.append(types.Part.from_text(text="Analyze this image clearly and thoroughly."))

    if parts:
        contents.append(types.Content(role="user", parts=parts))
    return contents


def generate_with_fallback(
    client: genai.Client,
    contents: list,
    depth_mode: str = "Detailed",
) -> tuple[str, str]:
    last_error: Exception | None = None
    instruction = (
        f"{SYSTEM_INSTRUCTION} {DEPTH_INSTRUCTIONS.get(depth_mode, DEPTH_INSTRUCTIONS['Detailed'])}"
    )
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
    if "threads" not in st.session_state:
        remote = load_threads_from_db()
        if remote:
            st.session_state.threads = remote
        else:
            first_id = str(uuid.uuid4())[:8]
            st.session_state.threads = {first_id: {"title": "New chat", "messages": []}}
    if not st.session_state.threads:
        first_id = str(uuid.uuid4())[:8]
        st.session_state.threads = {first_id: {"title": "New chat", "messages": []}}
    if (
        "active_thread_id" not in st.session_state
        or st.session_state.active_thread_id not in st.session_state.threads
    ):
        st.session_state.active_thread_id = next(iter(st.session_state.threads))
    if "voice_turn_counter" not in st.session_state:
        st.session_state.voice_turn_counter = 0
    if "upload_turn_counter" not in st.session_state:
        st.session_state.upload_turn_counter = 0


init_threads()

render_html(
    f"""
    <style>
    .stApp {{
        background-color: #0b0b0c;
        background-image: url("{WATERMARK_URI}");
        background-repeat: repeat;
        background-size: 260px 160px;
        color: #ffffff;
    }}
    [data-testid="stSidebar"] {{
        background-color: #111113;
        border-right: 1px solid #262629;
    }}
    .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 7rem;
    }}
    .daltel-top-bar {{
        position: sticky;
        top: 0.25rem;
        z-index: 20;
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        margin-bottom: 18px;
        border-radius: 14px;
        background: rgba(17, 17, 19, 0.92);
        backdrop-filter: blur(10px);
        border: 1px solid #2a2a2e;
    }}
    .daltel-top-title {{
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #ffffff;
    }}
    .daltel-photo-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin: 10px 0 8px 0;
    }}
    .daltel-photo-grid img {{
        width: 100%;
        height: 140px;
        object-fit: cover;
        border-radius: 10px;
        border: 1px solid #323238;
    }}
    [data-testid="stChatMessageAvatarUser"] {{
        display: none !important;
    }}
    [data-testid="stChatMessageAvatarAssistant"] {{
        background: transparent !important;
        border: none !important;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{
        background: #141416;
        border: 1px solid #27272c;
        border-radius: 16px;
        padding: 12px 16px;
        color: #ffffff;
    }}
    [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarAssistant"])) {{
        background: #1e293b;
        border: 1px solid #38bdf8;
        border-radius: 16px;
        padding: 10px 16px;
        color: #e0f2fe;
        margin-left: 12%;
    }}
    [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarAssistant"])) p,
    [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarAssistant"])) span {{
        color: #bae6fd !important;
    }}
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li {{
        font-size: 16px !important;
        line-height: 1.58 !important;
        letter-spacing: -0.005em;
    }}
    [data-testid="stChatMessageContent"] h1 {{
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        margin: 0.9rem 0 0.45rem 0 !important;
        color: #ffffff !important;
    }}
    [data-testid="stChatMessageContent"] h2 {{
        font-size: 1.28rem !important;
        font-weight: 700 !important;
        line-height: 1.3 !important;
        margin: 0.85rem 0 0.4rem 0 !important;
        color: #f8fafc !important;
    }}
    [data-testid="stChatMessageContent"] h3 {{
        font-size: 1.08rem !important;
        font-weight: 650 !important;
        line-height: 1.35 !important;
        margin: 0.7rem 0 0.3rem 0 !important;
        color: #e2e8f0 !important;
    }}
    [data-testid="stChatMessageContent"] strong {{
        color: #ffffff !important;
        font-weight: 700 !important;
    }}
    [data-testid="stChatInput"] textarea {{
        background-color: #17171a !important;
        color: #ffffff !important;
        border-color: #323238 !important;
    }}
    </style>
    """
)

render_html(
    f"""
    <div class="daltel-top-bar">
        {DALTEL_INLINE_SYMBOL}
        <div class="daltel-top-title">Daltel AI</div>
    </div>
    """
)

api_key = get_secret_value("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets and reboot.")
    st.stop()

with st.sidebar:
    st.image(DALTEL_SYMBOL_URI, width=48)
    st.subheader("Daltel AI")
    st.caption("Cloud storage: Connected" if storage_enabled() else "Cloud storage: Session + JSON")

    depth_mode = st.selectbox("Depth", ["Detailed", "Deep Dive", "Concise"], index=0)
    use_cross_chat_memory = st.toggle("Memory", value=True)
    speak_replies = st.toggle("Voice output", value=True)
    autoplay_latest = st.toggle("Autoplay reply", value=True)
    show_photos_in_replies = st.toggle("Reference photos", value=False)
    show_model_badge = st.toggle("Model tag", value=False)

    if st.button("New chat", use_container_width=True):
        new_id = str(uuid.uuid4())[:8]
        st.session_state.threads[new_id] = {"title": "New chat", "messages": []}
        st.session_state.active_thread_id = new_id
        st.session_state.voice_turn_counter += 1
        st.session_state.upload_turn_counter += 1
        sync_thread_to_db(new_id, st.session_state.threads[new_id])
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
                delete_thread_from_db(tid)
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
        old_ids = list(st.session_state.threads.keys())
        for old_id in old_ids:
            delete_thread_from_db(old_id)
        fresh_id = str(uuid.uuid4())[:8]
        st.session_state.threads = {fresh_id: {"title": "New chat", "messages": []}}
        st.session_state.active_thread_id = fresh_id
        st.session_state.voice_turn_counter += 1
        st.session_state.upload_turn_counter += 1
        st.rerun()

active_thread = st.session_state.threads[st.session_state.active_thread_id]
messages = active_thread["messages"]


def render_message(message: dict, autoplay: bool = False) -> None:
    role = "user" if message["role"] == "user" else "assistant"
    avatar = DALTEL_SYMBOL_URI if role == "assistant" else None
    with st.chat_message(role, avatar=avatar):
        if message.get("user_image"):
            st.image(message["user_image"], use_container_width=True)
        elif message.get("image_url"):
            st.image(message["image_url"], use_container_width=True)
        if message.get("user_audio"):
            st.audio(message["user_audio"], format="audio/wav")
        if message.get("content"):
            st.markdown(message["content"])
        photo_urls = message.get("photo_urls") or []
        if photo_urls and role == "assistant":
            tiles = "".join(f'<img src="{url}" alt="Reference photo"/>' for url in photo_urls[:4])
            render_html(f'<div class="daltel-photo-grid">{tiles}</div>')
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

dock_plus, dock_mic = st.columns([1, 4], vertical_alignment="center")
uploaded_image = None
uploaded_mime = "image/jpeg"
voice_input = None

with dock_plus:
    with st.popover("+", use_container_width=True):
        picked = st.file_uploader(
            "Attach image",
            type=["png", "jpg", "jpeg", "webp"],
            key=f"daltel_img_{st.session_state.upload_turn_counter}",
        )
        if picked is not None:
            uploaded_image = picked.getvalue()
            uploaded_mime = picked.type or "image/jpeg"
            st.caption(f"Attached: {picked.name}")

with dock_mic:
    if hasattr(st, "audio_input"):
        voice_input = st.audio_input(
            "Mic",
            key=f"daltel_voice_{st.session_state.voice_turn_counter}",
            label_visibility="collapsed",
        )

text_prompt = st.chat_input("Ask Daltel AI")

submitted_audio = None
submitted_text = None
submitted_image = uploaded_image

if voice_input is not None:
    audio_bytes = voice_input.getvalue()
    current_hash = hash(audio_bytes)
    if audio_bytes and current_hash != st.session_state.get("last_processed_audio_hash"):
        st.session_state.last_processed_audio_hash = current_hash
        submitted_audio = audio_bytes
        submitted_text = text_prompt
elif text_prompt:
    submitted_text = text_prompt
elif submitted_image is not None and st.button("Send attached image"):
    submitted_text = "Analyze this image."

if submitted_text or submitted_audio is not None:
    is_voice_turn = submitted_audio is not None
    display_text = submitted_text if submitted_text else "Voice message"
    if active_thread["title"] == "New chat":
        active_thread["title"] = display_text[:32].strip() or "Voice chat"

    stored_image_url = None
    if submitted_image is not None:
        stored_image_url = upload_image_to_storage(
            submitted_image,
            uploaded_mime,
            st.session_state.active_thread_id,
        )

    user_msg = {
        "role": "user",
        "content": display_text,
        "user_audio": submitted_audio,
        "user_image": submitted_image,
        "image_url": stored_image_url,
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
                image_bytes=submitted_image,
                image_mime=uploaded_mime,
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

    photo_urls = (
        fetch_reference_photos(display_text, limit=4)
        if show_photos_in_replies and submitted_image is None
        else []
    )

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
        "photo_urls": photo_urls,
        "reply_audio": reply_audio,
        "should_autoplay": bool(reply_audio and (autoplay_latest or is_voice_turn)),
    }
    messages.append(assistant_msg)
    sync_thread_to_db(st.session_state.active_thread_id, active_thread)
    if submitted_audio is not None:
        st.session_state.voice_turn_counter += 1
    if submitted_image is not None:
        st.session_state.upload_turn_counter += 1
    st.rerun()









