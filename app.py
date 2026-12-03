import json
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from mem0 import Memory
from pypdf import PdfReader

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="Self-Learning AI Agent", page_icon="🧠", layout="wide")

if not api_key:
    st.error("Error: .env file madhe GEMINI_API_KEY sapadli nahi!")
    st.stop()

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
METADATA_FILE = "memory_metadata.json"

PROFILES = {
    "Personal": "atharv",
    "B.Tech Study": "atharv_study",
    "Student Web Solutions": "atharv_work",
}


def load_metadata():
    if not os.path.exists(METADATA_FILE):
        save_metadata(EMBEDDING_MODEL)
        return {"embedding_model": EMBEDDING_MODEL}
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_metadata(model_name):
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump({"embedding_model": model_name}, f, indent=2)


def get_user_memories(memory_obj, uid):
    try:
        res = memory_obj.get_all(filters={"user_id": uid})
    except TypeError:
        res = memory_obj.get_all(user_id=uid)
    return res.get("results", []) if isinstance(res, dict) else res


def reembed_all_memories(memory_obj):
    for uid in PROFILES.values():
        items = get_user_memories(memory_obj, uid)
        texts = [item["memory"] for item in items if item.get("memory")]
        for item in items:
            if item.get("id"):
                memory_obj.delete(item["id"])
        for text in texts:
            try:
                memory_obj.add(text, user_id=uid, infer=False)
            except TypeError:
                memory_obj.add(text, user_id=uid)
    save_metadata(EMBEDDING_MODEL)


def search_web(query, max_results=3):
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return ""
        formatted = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            formatted.append(f"- {title}: {body} ({href})")
        return "\n".join(formatted)
    except Exception as e:
        return f"(Web search unavailable: {e})"


def extract_pdf_text(uploaded_file, max_chars=15000):
    reader = PdfReader(uploaded_file)
    pages_text = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n".join(pages_text).strip()
    return full_text[:max_chars], len(reader.pages)


@st.cache_resource
def init_agent():
    config = {
        "llm": {
            "provider": "gemini",
            "config": {
                "model": MODEL_NAME,
                "temperature": 0.2,
                "max_tokens": 1500,
            },
        },
        "embedder": {
            "provider": "gemini",
            "config": {
                "model": EMBEDDING_MODEL,
                "embedding_dims": 768,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "atharv_ai_memory",
                "path": "./qdrant_db",
                "embedding_model_dims": 768,
            },
        },
    }
    memory = Memory.from_config(config)
    client = genai.Client(api_key=api_key)
    return memory, client


memory, client = init_agent()
metadata = load_metadata()
saved_embed_model = metadata.get("embedding_model")

# --- Sidebar ---
with st.sidebar:
    st.title("🧠 Agent Memory")

    # 1. Multi-Profile Switcher
    selected_profile = st.selectbox("👤 Active Profile", list(PROFILES.keys()))
    current_user_id = PROFILES[selected_profile]
    user_filter = {"user_id": current_user_id}

    if st.session_state.get("active_profile") != selected_profile:
        st.session_state.active_profile = selected_profile
        st.session_state.messages = []

    # 2. Smart Tools (Phase 2)
    st.divider()
    st.subheader("🛠️ Smart Tools")
    use_web_search = st.toggle("🌐 Live Web Search", value=False)

    uploaded_pdf = st.file_uploader("📄 Upload PDF / Notes", type=["pdf"])
    pdf_text = ""
    if uploaded_pdf is not None:
        file_key = (uploaded_pdf.name, uploaded_pdf.size)
        if st.session_state.get("pdf_key") != file_key:
            text, page_count = extract_pdf_text(uploaded_pdf)
            st.session_state.pdf_key = file_key
            st.session_state.pdf_text = text
            st.session_state.pdf_pages = page_count
        pdf_text = st.session_state.get("pdf_text", "")
        st.success(f"Loaded: {uploaded_pdf.name} ({st.session_state.pdf_pages} pages)")
    else:
        st.session_state.pop("pdf_key", None)
        st.session_state.pop("pdf_text", None)

    # 3. Embedding Model Tracking
    st.divider()
    if saved_embed_model != EMBEDDING_MODEL:
        st.warning(
            f"Embedding model badlala aahe!\n"
            f"Saved: `{saved_embed_model}` -> Current: `{EMBEDDING_MODEL}`"
        )
        if st.button("🔁 Re-embed All Memories", use_container_width=True):
            with st.spinner("Memories re-embed hot aahet..."):
                reembed_all_memories(memory)
            st.success("Re-embedding purna zala!")
            st.rerun()
    else:
        st.caption(f"Embedder: `{EMBEDDING_MODEL}` ✅")

    st.caption(f"**{selected_profile}** profile chya saved memories:")

    if st.button("🔄 Refresh Memories", use_container_width=True):
        st.rerun()

    items = get_user_memories(memory, current_user_id)

    if not items:
        st.info("Ya profile madhe ajun kontihi memory save zali nahiye.")
    else:
        for idx, item in enumerate(items, 1):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{idx}.** {item['memory']}")
            with col2:
                mem_id = item.get("id")
                if mem_id and st.button("✖", key=f"del_{mem_id}", help="Delete this memory"):
                    memory.delete(mem_id)
                    st.rerun()

    st.divider()
    if st.button("🧹 Clear Chat Screen", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
st.title("🤖 Self-Learning AI Agent")

active_modes = [f"Profile: **{selected_profile}**"]
if use_web_search:
    active_modes.append("🌐 Web Search ON")
if pdf_text:
    active_modes.append(f"📄 PDF: {uploaded_pdf.name}")
st.caption(" | ".join(active_modes))

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Kahi hi vichar... (e.g. Summarize this PDF or latest news)"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Vichar kartoy aani mahiti shodhtoy..."):
            try:
                search_res = memory.search(query=user_input, filters=user_filter, limit=5)
            except TypeError:
                search_res = memory.search(query=user_input, user_id=current_user_id, limit=5)

            mem_list = search_res.get("results", []) if isinstance(search_res, dict) else search_res
            past_memories = "\n".join([f"- {item['memory']}" for item in mem_list])

            web_section = ""
            if use_web_search:
                web_results = search_web(user_input)
                if web_results:
                    web_section = f"\nLive Web Search Results:\n{web_results}\n"

            pdf_section = ""
            if pdf_text:
                pdf_section = (
                    f"\nUploaded PDF Document ({uploaded_pdf.name}) Content:\n"
                    f"{pdf_text}\n"
                )

            prompt = (
                f"You are a helpful, friendly personal AI assistant.\n"
                f"Current workspace profile: {selected_profile}\n"
                f"What you remember about the user:\n"
                f"{past_memories if past_memories else 'No memories saved yet.'}\n"
                f"{web_section}"
                f"{pdf_section}\n"
                f"Use the memory, web search results, or PDF content above whenever relevant. "
                f"Reply clearly and naturally to the user's message below:\n"
                f"User: {user_input}"
            )

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            reply = response.text
            st.markdown(reply)

            memory.add(
                [
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": reply},
                ],
                user_id=current_user_id,
            )

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()