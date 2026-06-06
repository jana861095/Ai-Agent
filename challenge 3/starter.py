# ============================================================
# Challenge 3 - Memory Agent using Strands SDK + Ollama
# ============================================================
# Persistent memory is implemented WITHOUT mem0/FAISS/Qdrant
# to avoid Python 3.14 compatibility issues with those libraries.
#
# Instead we build a lightweight memory layer ourselves:
#   - Facts are stored in a local JSON file (memory.json)
#   - Ollama embeds each fact as a vector using llama3.2:3b
#   - Cosine similarity finds relevant memories for each query
#   - Everything runs 100% locally, no extra packages needed
#
# Setup – run these commands once before starting:
#
#   pip install strands-agents strands-agents-tools
#
# That's it. No mem0, no faiss, no qdrant, no sentence-transformers.
# ============================================================


# ── Step 1: Imports ──────────────────────────────────────────
import os
import json
import math
import warnings
import requests                               # stdlib on Python 3; used to call Ollama

warnings.filterwarnings("ignore")

from strands import Agent
from strands.models.ollama import OllamaModel


# ── Step 2: Paths ────────────────────────────────────────────
# All memories are persisted in a single JSON file next to this script.
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(BASE_DIR, "memory.json")

OLLAMA_URL  = "http://localhost:11434"
EMBED_MODEL = "llama3.2:3b"   # used for both chat and embeddings
USER_ID     = "user_001"


# ── Step 3: Low-level vector helpers ────────────────────────

def get_embedding(text: str) -> list[float]:
    """
    Call Ollama's /api/embed endpoint to turn *text* into a vector.
    Returns a list of floats (the embedding).
    """
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    # Ollama returns {"embeddings": [[...floats...]]}
    return data["embeddings"][0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Returns a value between -1 (opposite) and 1 (identical).
    """
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ── Step 4: Memory storage helpers ──────────────────────────

def load_memories() -> list[dict]:
    """
    Load all memories from the JSON file.
    Each memory is a dict: {"text": str, "embedding": list[float]}
    """
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_memories(memories: list[dict]) -> None:
    """Persist the memories list back to disk."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)


def add_memory(fact: str) -> None:
    """
    Embed *fact* and append it to the memory store.
    Avoids duplicates by skipping facts with similarity > 0.95.
    """
    memories = load_memories()
    new_vec  = get_embedding(fact)

    # Deduplication: skip if a very similar fact already exists
    for mem in memories:
        if cosine_similarity(mem["embedding"], new_vec) > 0.95:
            return   # already stored

    memories.append({"text": fact, "embedding": new_vec})
    save_memories(memories)


def search_memory(query: str, top_k: int = 5) -> list[str]:
    """
    Find the *top_k* most relevant memories for *query* using
    cosine similarity over stored embeddings.
    Returns a list of plain-text fact strings.
    """
    memories = load_memories()
    if not memories:
        return []

    query_vec = get_embedding(query)

    # Score every stored memory against the query
    scored = [
        (cosine_similarity(mem["embedding"], query_vec), mem["text"])
        for mem in memories
    ]

    # Sort by score descending, keep top_k with score > 0.3
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for score, text in scored[:top_k] if score > 0.3]


def get_all_memories() -> list[str]:
    """Return every stored fact as plain text (for 'show memory' command)."""
    return [mem["text"] for mem in load_memories()]


# ── Step 5: Fact extractor ───────────────────────────────────
# Ask the LLM to pull out storable facts from a conversation turn.
# Returns a list of short fact strings, or an empty list if nothing notable.

def extract_facts(user_msg: str, agent_reply: str) -> list[str]:
    """
    Send the conversation exchange to Ollama and ask it to extract
    any personal facts worth remembering.
    """
    prompt = f"""Extract personal facts from this conversation that are worth remembering for future reference.
Examples of facts to extract: name, age, job, hobbies, preferences, goals.
Return ONLY a JSON array of short fact strings, e.g. ["User's name is Alice", "User likes hiking"].
If there are no notable facts, return an empty array: []

User said: {user_msg}
Assistant replied: {agent_reply}

JSON array:"""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model":  EMBED_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=60,
    )
    response.raise_for_status()
    raw = response.json().get("response", "[]").strip()

    # Parse the JSON array; fall back to empty list on any parse error
    try:
        # Find the array even if the model adds extra text around it
        start = raw.index("[")
        end   = raw.rindex("]") + 1
        facts = json.loads(raw[start:end])
        return [f for f in facts if isinstance(f, str) and f.strip()]
    except (ValueError, json.JSONDecodeError):
        return []


# ── Step 6: Create the Strands Agent ────────────────────────
print("Starting Memory Agent…")

ollama_model = OllamaModel(
    host=OLLAMA_URL,
    model_id=EMBED_MODEL,
)

agent = Agent(
    model=ollama_model,
    system_prompt=(
        "You are a helpful personal assistant with long-term memory.\n"
        "When you see a 'Relevant memories' section at the top of a message, "
        "use those facts to give personalised answers.\n"
        "If the user shares personal info, acknowledge it naturally."
    ),
)

print("Memory Agent ready. Memories are saved to:", MEMORY_FILE)


# ── Step 7: Interactive loop ─────────────────────────────────
print("\n" + "=" * 58)
print("  Memory Agent  –  Strands SDK + Ollama (no mem0/faiss)")
print("=" * 58)
print("  Try saying:")
print("  • 'My name is Thamarai'")
print("  • 'I am 28 years old and I love Python'")
print("  • 'What is my name?'       ← agent will recall it")
print("  • 'What do I like?'")
print("  • 'show memory'            ← list all stored facts")
print("  Type 'exit' or 'quit' to stop.")
print("=" * 58)

while True:
    # ── Get user input ───────────────────────────────────────
    user_input = input("\nYou: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye! Your memories are saved to memory.json.")
        break

    if not user_input:
        continue

    # ── Special: show all stored memories ───────────────────
    if user_input.lower() in ["show memory", "list memory", "what do you remember"]:
        all_facts = get_all_memories()
        if all_facts:
            print("\n🧠 Everything I remember about you:")
            for i, fact in enumerate(all_facts, start=1):
                print(f"  {i}. {fact}")
        else:
            print("\n🧠 I don't have any memories stored yet.")
        continue

    # ── Step A: Retrieve relevant memories ──────────────────
    # Embed the user's query and find the closest stored facts.
    relevant = search_memory(user_input, top_k=5)

    # ── Step B: Build an enriched prompt ────────────────────
    # Prepend retrieved facts so the LLM can use them in its reply.
    if relevant:
        memory_block = "📌 Relevant memories:\n" + "\n".join(
            f"  {i}. {fact}" for i, fact in enumerate(relevant, start=1)
        )
        enriched_prompt = f"{memory_block}\n\nUser message: {user_input}"
    else:
        enriched_prompt = user_input

    # ── Step C: Call the agent ───────────────────────────────
    print("\nAgent: ", end="", flush=True)
    response     = agent(enriched_prompt)
    agent_reply  = str(response)

    # ── Step D: Extract and save new facts ──────────────────
    # Ask the LLM what facts (if any) are worth remembering.
    new_facts = extract_facts(user_input, agent_reply)
    for fact in new_facts:
        add_memory(fact)
        print(f"  💾 Remembered: {fact}")
