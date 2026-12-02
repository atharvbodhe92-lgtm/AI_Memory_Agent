import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from mem0 import Memory

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="Self-Learning AI Agent", page_icon="🧠", layout="wide")

if not api_key:
    st.error("Error: .env file madhe GEMINI_API_KEY sapadli nahi!")
    st.stop()

MODEL_NAME = "gemini-3.5-flash-lite"
USER_ID = "atharv"
USER_FILTER = {"user_id": USER_ID}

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
                "model": "gemini-embedding-001",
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

# --- Sidebar: Saved Memories ---
with st.sidebar:
    st.title("🧠 Agent Memory")
    st.caption("Local Qdrant DB madhe save zalelya goshti:")

    if st.button("🔄 Refresh Memories", use_container_width=True):
        st.rerun()

    try:
        all_mem = memory.get_all(filters=USER_FILTER)
    except TypeError:
        all_mem = memory.get_all(user_id=USER_ID)

    items = all_mem.get("results", []) if isinstance(all_mem, dict) else all_mem

    if not items:
        st.info("Ajun kontihi memory save zali nahiye.")
    else:
        for idx, item in enumerate(items, 1):
            st.markdown(f"**{idx}.** {item['memory']}")

    st.divider()
    if st.button("🗑️ Clear Chat Screen", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
st.title("🤖 Self-Learning AI Agent")
st.caption("Powered by Google Gemini + Mem0 + Qdrant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Kahi hi vichar... (e.g. Who am I?)"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Vichar kartoy aani memory check kartoy..."):
            search_res = memory.search(query=user_input, filters=USER_FILTER, limit=5)
            mem_list = search_res.get("results", []) if isinstance(search_res, dict) else search_res
            past_memories = "\n".join([f"- {item['memory']}" for item in mem_list])

            prompt = (
                f"You are a helpful, friendly personal AI assistant.\n"
                f"Here is what you remember about the user from past conversations:\n"
                f"{past_memories if past_memories else 'No memories saved yet.'}\n\n"
                f"Reply naturally to the user's message below:\n"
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
                user_id=USER_ID,
            )

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()