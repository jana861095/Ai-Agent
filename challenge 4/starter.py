# ============================================================
# Challenge 4 - Full Agent using Strands SDK + Ollama + Mem0
# ============================================================
# This is the "full stack" agent that combines everything from
# the previous challenges into one cohesive system:
#
#   ✅ Three custom tools  (calculator, weather, age calculator)
#   ✅ Persistent memory   (Mem0 backed by a local FAISS index)
#   ✅ Interactive chat loop with user-info recall
#   ✅ 100% local          (Ollama llama3.2:3b, no cloud APIs)
#
# ── One-time setup ──────────────────────────────────────────
#   pip install strands-agents strands-agents-tools
#   pip install mem0ai faiss-cpu sentence-transformers
#
# Make sure Ollama is running and you have pulled the model:
#   ollama pull llama3.2:3b
# ============================================================


# ════════════════════════════════════════════════════════════
# SECTION 1 – Imports
# ════════════════════════════════════════════════════════════
# We pull in everything we need up front so the rest of the
# file reads top-to-bottom without surprises.

import os                          # file-path helpers
import warnings                    # suppress noisy 3rd-party warnings
from datetime import datetime      # used by the age calculator

warnings.filterwarnings("ignore")  # keep the terminal output clean

# Strands core
from strands import Agent, tool
from strands.models.ollama import OllamaModel

# Mem0 – the memory layer we will wire to a local FAISS index
from mem0 import Memory


# ════════════════════════════════════════════════════════════
# SECTION 2 – Mem0 / FAISS Memory Setup
# ════════════════════════════════════════════════════════════
# Mem0 is a high-level memory library that handles:
#   • Embedding text into vectors
#   • Storing those vectors in a vector database (FAISS here)
#   • Searching memories by semantic similarity
#
# We configure it to:
#   • Use sentence-transformers for embeddings (fully local)
#   • Store the FAISS index in a folder beside this script
#   • Use Ollama (llama3.2:3b) as the LLM for fact extraction
#
# The FAISS index is saved to disk so memories survive restarts.

# Resolve an absolute path for the FAISS persistence directory
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
FAISS_PATH    = os.path.join(BASE_DIR, "faiss_memory")  # folder created automatically

# A fixed user identifier – all memories are tagged to this ID
# so you could support multiple users by changing this string
USER_ID = "user_001"

# Mem0 configuration dictionary
# See: https://docs.mem0.ai/components/vectordbs/faiss
mem0_config = {
    # ── Vector store ────────────────────────────────────────
    # Use FAISS as the backend; no server required.
    "vector_store": {
        "provider": "faiss",
        "config": {
            "embedding_model_dims": 384,        # must match the embedder below
            "path": FAISS_PATH,                 # where to persist the index
        },
    },
    # ── Embedder ─────────────────────────────────────────────
    # sentence-transformers/all-MiniLM-L6-v2 is a small, fast,
    # 384-dimensional model that runs locally without a GPU.
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    },
    # ── LLM used by Mem0 for fact extraction ─────────────────
    # Mem0 uses an LLM internally to decide what facts to store.
    # We point it at our local Ollama instance.
    # Note: Mem0's OllamaConfig uses 'ollama_base_url', not 'host'.
    "llm": {
        "provider": "ollama",
        "config": {
            "model":           "llama3.2:3b",
            "ollama_base_url": "http://localhost:11434",
        },
    },
}

# Initialise the Mem0 Memory object.
# On first run this downloads all-MiniLM-L6-v2 (~22 MB) once.
print("Initialising Mem0 + FAISS memory layer…")
memory = Memory.from_config(mem0_config)
print(f"Memory ready  →  index stored in: {FAISS_PATH}\n")


# ════════════════════════════════════════════════════════════
# SECTION 3 – Tool Definitions
# ════════════════════════════════════════════════════════════
# Each function decorated with @tool becomes a callable skill
# that the Strands agent can invoke autonomously.
# The docstring is the "tool description" the LLM reads to
# decide when and how to call each tool.

# ── Tool 1: Calculator ───────────────────────────────────────
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Supports +, -, *, /, ** (power), % (modulo), and parentheses.
    Example: '(3 + 5) * 2' → 'Result: 16'
    Always use this tool for any arithmetic instead of guessing.
    """
    try:
        # Restrict eval to math-only by stripping all built-ins.
        # This prevents accidental (or malicious) code execution.
        result = eval(expression, {"__builtins__": {}})
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


# ── Tool 2: Weather ──────────────────────────────────────────
@tool
def get_weather(city: str) -> str:
    """
    Return the current weather for a given city.
    Simulated data – swap the dict for a real API (e.g. OpenWeatherMap)
    when you are ready for production.
    Use this tool whenever the user asks about weather in a city.
    """
    # Simulated weather database
    weather_data = {
        "new york":    {"condition": "Partly Cloudy", "temp_c": 18, "humidity": 65},
        "london":      {"condition": "Rainy",          "temp_c": 12, "humidity": 82},
        "tokyo":       {"condition": "Sunny",          "temp_c": 25, "humidity": 55},
        "sydney":      {"condition": "Clear",          "temp_c": 22, "humidity": 60},
        "paris":       {"condition": "Overcast",       "temp_c": 15, "humidity": 74},
        "dubai":       {"condition": "Hot and Sunny",  "temp_c": 38, "humidity": 40},
        "toronto":     {"condition": "Snowy",          "temp_c": -3, "humidity": 78},
        "los angeles": {"condition": "Sunny",          "temp_c": 28, "humidity": 45},
        "singapore":   {"condition": "Humid & Cloudy", "temp_c": 30, "humidity": 88},
        "mumbai":      {"condition": "Monsoon",        "temp_c": 29, "humidity": 90},
    }

    key = city.lower().strip()
    if key in weather_data:
        w      = weather_data[key]
        temp_f = round(w["temp_c"] * 9 / 5 + 32, 1)
        return (
            f"Weather in {city.title()}:\n"
            f"  Condition  : {w['condition']}\n"
            f"  Temperature: {w['temp_c']}°C / {temp_f}°F\n"
            f"  Humidity   : {w['humidity']}%"
        )
    available = ", ".join(c.title() for c in weather_data)
    return (
        f"No weather data for '{city}'. "
        f"Available cities: {available}."
    )


# ── Tool 3: Age Calculator ───────────────────────────────────
@tool
def calculate_age(birth_year: int) -> str:
    """
    Calculate a person's current age given their birth year.
    Also shows how many years until their next milestone birthday
    (the next multiple of 10 after their current age).
    Use this tool whenever the user asks how old they are or
    gives you a birth year.
    """
    current_year = datetime.now().year

    if birth_year > current_year:
        return f"Error: Birth year {birth_year} is in the future."
    if birth_year < 1900:
        return f"Error: Birth year {birth_year} is implausibly old."

    age              = current_year - birth_year
    next_milestone   = ((age // 10) + 1) * 10
    years_to_milestone = next_milestone - age

    return (
        f"Age Information:\n"
        f"  Birth Year    : {birth_year}\n"
        f"  Current Year  : {current_year}\n"
        f"  Current Age   : {age} years old\n"
        f"  Next Milestone: {next_milestone} "
        f"(in {years_to_milestone} year{'s' if years_to_milestone != 1 else ''})"
    )


# ════════════════════════════════════════════════════════════
# SECTION 4 – Strands Agent Setup
# ════════════════════════════════════════════════════════════
# We create the Ollama-backed model and hand it — along with
# the three tools — to the Strands Agent.

ollama_model = OllamaModel(
    host="http://localhost:11434",
    model_id="llama3.2:3b",
)

agent = Agent(
    model=ollama_model,
    tools=[calculator, get_weather, calculate_age],
    system_prompt=(
        "You are a helpful personal assistant with persistent memory and tools.\n\n"
        "Tools available to you:\n"
        "  • calculator      – evaluate any math expression\n"
        "  • get_weather     – look up weather for a city\n"
        "  • calculate_age   – compute age from a birth year\n\n"
        "Memory:\n"
        "  When you see a '📌 Relevant memories' block at the top of a message, "
        "use those recalled facts to give personalised, context-aware replies.\n"
        "  Acknowledge personal information the user shares (name, age, preferences, etc.) "
        "naturally – do not repeat it robotically.\n\n"
        "Always prefer tools over mental arithmetic or guessing."
    ),
)


# ════════════════════════════════════════════════════════════
# SECTION 5 – Memory Helper Functions
# ════════════════════════════════════════════════════════════
# These thin wrappers keep the chat loop clean by hiding the
# Mem0 API details.

def remember(user_message: str, agent_reply: str) -> None:
    """
    Store a conversation turn in Mem0.
    Mem0 internally extracts facts and embeds them into FAISS.
    The 'messages' format mirrors the OpenAI conversation schema
    that Mem0 expects.
    """
    memory.add(
        messages=[
            {"role": "user",      "content": user_message},
            {"role": "assistant", "content": agent_reply},
        ],
        user_id=USER_ID,
    )


def recall(query: str, top_k: int = 5) -> list[str]:
    """
    Search Mem0 for the most relevant stored memories.
    Returns a list of plain-text fact strings.
    top_k controls how many memories are returned.

    Note (Mem0 v1.1+): user_id must be passed inside filters={},
    not as a top-level argument. The return value is a dict with
    a "results" key, not a bare list.
    """
    response = memory.search(
        query=query,
        filters={"user_id": USER_ID},
        top_k=top_k,
    )
    # Mem0 v1.1+ returns {"results": [{"memory": "...", ...}, ...]}
    results = response.get("results", response) if isinstance(response, dict) else response
    return [r["memory"] for r in results if "memory" in r]


def show_all_memories() -> list[str]:
    """
    Retrieve every memory stored for USER_ID.
    Used by the 'show memory' command in the chat loop.

    Note (Mem0 v1.1+): user_id must be passed inside filters={}.
    Return value is a dict with a "results" key.
    """
    response = memory.get_all(filters={"user_id": USER_ID})
    all_mems = response.get("results", response) if isinstance(response, dict) else response
    return [m["memory"] for m in all_mems if "memory" in m]


# ════════════════════════════════════════════════════════════
# SECTION 6 – Interactive Chat Loop
# ════════════════════════════════════════════════════════════
# This is the main loop the user interacts with.
# Each iteration:
#   1. Reads user input
#   2. Searches Mem0 for relevant memories
#   3. Prepends those memories to the prompt (RAG-style)
#   4. Calls the Strands agent (which may invoke tools)
#   5. Saves the exchange back to Mem0 for future recall

print("=" * 60)
print("  Full Agent  –  Strands SDK + Ollama + Mem0 + FAISS")
print("=" * 60)
print("  Tools : calculator | weather | age calculator")
print("  Memory: persistent across sessions (FAISS index)")
print()
print("  Try asking:")
print("  • 'My name is Alex and I love hiking'")
print("  • 'What is (512 * 3) + 144?'")
print("  • 'What is the weather in Tokyo?'")
print("  • 'I was born in 1992, how old am I?'")
print("  • 'What is my name?'          ← tests memory recall")
print("  • 'show memory'               ← lists all stored facts")
print("  • 'clear memory'              ← wipes the memory store")
print("  Type 'exit' or 'quit' to stop.")
print("=" * 60)

while True:
    # ── Read input ───────────────────────────────────────────
    user_input = input("\nYou: ").strip()

    # ── Exit ─────────────────────────────────────────────────
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye! Your memories are saved and will be here next time.")
        break

    # ── Skip blank lines ─────────────────────────────────────
    if not user_input:
        continue

    # ── Special command: show memory ─────────────────────────
    # Lets the user inspect everything that has been remembered.
    if user_input.lower() in ["show memory", "list memory", "what do you remember"]:
        facts = show_all_memories()
        if facts:
            print("\n🧠 Everything I remember about you:")
            for i, fact in enumerate(facts, start=1):
                print(f"  {i}. {fact}")
        else:
            print("\n🧠 I don't have any memories stored yet.")
        continue

    # ── Special command: clear memory ────────────────────────
    # Removes all stored memories for the current user.
    if user_input.lower() in ["clear memory", "forget everything", "reset memory"]:
        confirm = input("  ⚠️  This will delete ALL memories. Type 'yes' to confirm: ").strip()
        if confirm.lower() == "yes":
            # Mem0 delete_all removes every memory for a given user_id
            memory.delete_all(user_id=USER_ID)
            print("  🗑️  All memories cleared.")
        else:
            print("  Cancelled.")
        continue

    # ── Step A: Recall relevant memories ─────────────────────
    # Embed the user's query and retrieve semantically similar
    # facts from the FAISS index.
    relevant_memories = recall(user_input, top_k=5)

    # ── Step B: Build the enriched prompt ────────────────────
    # If we found relevant memories, prepend them to the message
    # so the LLM has context before it formulates a reply.
    if relevant_memories:
        memory_block = "📌 Relevant memories:\n" + "\n".join(
            f"  {i}. {fact}" for i, fact in enumerate(relevant_memories, start=1)
        )
        enriched_prompt = f"{memory_block}\n\nUser message: {user_input}"
    else:
        enriched_prompt = user_input

    # ── Step C: Call the Strands agent ───────────────────────
    # The agent decides whether to answer directly or call a tool.
    print("\nAgent: ", end="", flush=True)
    response    = agent(enriched_prompt)
    agent_reply = str(response)

    # ── Step D: Save the exchange to memory ──────────────────
    # We store the original user message (not the enriched prompt)
    # so the memory stays clean and readable.
    try:
        remember(user_input, agent_reply)
        # Confirm that new facts were saved (optional visual feedback)
        print("  💾 Memory updated.")
    except Exception as mem_err:
        # Memory errors should never crash the chat loop
        print(f"  ⚠️  Memory save failed: {mem_err}")
