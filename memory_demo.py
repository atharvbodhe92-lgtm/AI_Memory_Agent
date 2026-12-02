import os
from dotenv import load_dotenv
from google import genai
from mem0 import Memory

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: .env file madhe GEMINI_API_KEY sapadli nahi!")
    exit()

MODEL_NAME = "gemini-3.5-flash-lite"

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
USER_ID = "atharv"
USER_FILTER = {"user_id": USER_ID}

print("\nSelf-Learning AI Agent chalu zala aahe!")
print("Commands: 'memories' (save kelelya goshti pahnyasathi) | 'exit' (band karnyasathi)\n")

try:
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit"]:
            print("Agent band hot aahe. Bye!")
            break

        if user_input.lower() == "memories":
            try:
                all_mem = memory.get_all(filters=USER_FILTER)
            except TypeError:
                all_mem = memory.get_all(user_id=USER_ID)
            items = all_mem.get("results", []) if isinstance(all_mem, dict) else all_mem
            print("\n--- Saved Memories ---")
            if not items:
                print("Ajun kontihi memory save zali nahiye.")
            else:
                for idx, item in enumerate(items, 1):
                    print(f"{idx}. {item['memory']}")
            print("----------------------\n")
            continue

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
        print(f"\nAI: {reply}\n")

        memory.add(
            [
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": reply},
            ],
            user_id=USER_ID,
        )
finally:
    try:
        memory.vector_store.client.close()
    except Exception:
        pass