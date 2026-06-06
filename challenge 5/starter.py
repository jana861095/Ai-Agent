# ============================================================
# Challenge 5 - MCP Chatbot using Strands SDK + Ollama
# ============================================================
# This challenge demonstrates the Model Context Protocol (MCP)
# integrated with the Strands SDK and a local Ollama model.
#
# What is MCP?
#   MCP (Model Context Protocol) is an open standard that lets
#   AI agents communicate with external tools/services through
#   a unified interface.  An MCP *server* exposes tools; an MCP
#   *client* (our agent here) discovers and calls those tools.
#
# Architecture used here:
#
#   ┌────────────────┐        stdio        ┌─────────────────┐
#   │  Strands Agent │ ◄──────────────────► │  MCP Server     │
#   │  (llama3.2:3b) │   (MCPClient)        │  (local Python) │
#   └────────────────┘                      └─────────────────┘
#
#   The MCP server is a small Python script (mcp_server.py)
#   that is launched as a subprocess.  Strands communicates with
#   it over stdin/stdout using the MCP JSON-RPC protocol.
#
# Tools exposed by the local MCP server:
#   • add_numbers        – add two numbers
#   • multiply_numbers   – multiply two numbers
#   • get_current_time   – return the current date/time
#   • reverse_string     – reverse any string
#   • word_count         – count words in a sentence
#
# ── One-time setup ──────────────────────────────────────────
#
#   1. Install Python packages:
#        pip install strands-agents strands-agents-tools mcp
#
#   2. Make sure Ollama is installed and running, then pull the model:
#        ollama pull llama3.2:3b
#
#   3. Both files (starter.py and mcp_server.py) must be in the
#      same folder.  Run the chatbot with:
#        python starter.py
#
#      The chatbot auto-launches mcp_server.py as a subprocess –
#      you do NOT need to start it manually.
#
# ── File layout ─────────────────────────────────────────────
#
#   challenge 5/
#   ├── starter.py      ← this file  (the chatbot / MCP client)
#   └── mcp_server.py   ← auto-generated below (the MCP server)
#
# ============================================================


# ════════════════════════════════════════════════════════════
# SECTION 1 – Imports
# ════════════════════════════════════════════════════════════

import os          # path helpers, used to locate mcp_server.py
import sys         # sys.executable → current Python interpreter
import textwrap    # de-indent multi-line strings cleanly

# Strands core classes
from strands import Agent
from strands.models.ollama import OllamaModel

# Strands MCP integration
# MCPClient manages the subprocess, the JSON-RPC transport, and
# exposes all MCP server tools to the Strands Agent automatically.
from strands.tools.mcp import MCPClient

# ════════════════════════════════════════════════════════════
# SECTION 2 – Auto-generate the MCP Server Script
# ════════════════════════════════════════════════════════════
# We write mcp_server.py next to this file so the repo stays
# self-contained.  If the file already exists we skip writing.
#
# mcp_server.py uses the official 'mcp' package (FastMCP helper)
# to expose five simple tools over the stdio transport.
# FastMCP handles all JSON-RPC plumbing for us.

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MCP_SERVER_PATH = os.path.join(BASE_DIR, "mcp_server.py")

MCP_SERVER_CODE = textwrap.dedent("""\
    # ============================================================
    # mcp_server.py  –  Local MCP Server for Challenge 5
    # ============================================================
    # Run by starter.py as a subprocess; communicates over stdio.
    # Uses FastMCP from the 'mcp' package to register tools.
    # ============================================================

    from datetime import datetime
    from mcp.server.fastmcp import FastMCP

    # Create the FastMCP server instance.
    # The name appears in tool listings and logs.
    mcp = FastMCP("LocalToolServer")


    # ── Tool 1: Add Numbers ──────────────────────────────────
    @mcp.tool()
    def add_numbers(a: float, b: float) -> str:
        \"\"\"Add two numbers together and return the result.\"\"\"
        result = a + b
        return f"{a} + {b} = {result}"


    # ── Tool 2: Multiply Numbers ─────────────────────────────
    @mcp.tool()
    def multiply_numbers(a: float, b: float) -> str:
        \"\"\"Multiply two numbers and return the result.\"\"\"
        result = a * b
        return f"{a} × {b} = {result}"


    # ── Tool 3: Get Current Time ─────────────────────────────
    @mcp.tool()
    def get_current_time() -> str:
        \"\"\"Return the current date and time.\"\"\"
        now = datetime.now()
        return now.strftime("Today is %A, %B %d, %Y. The time is %I:%M %p.")


    # ── Tool 4: Reverse String ───────────────────────────────
    @mcp.tool()
    def reverse_string(text: str) -> str:
        \"\"\"Reverse the characters in a string.\"\"\"
        return f'Reversed: "{text[::-1]}"'


    # ── Tool 5: Word Count ───────────────────────────────────
    @mcp.tool()
    def word_count(sentence: str) -> str:
        \"\"\"Count the number of words in a sentence.\"\"\"
        count = len(sentence.split())
        return f'The sentence has {count} word{"s" if count != 1 else ""}.'


    # ── Entry point ──────────────────────────────────────────
    # run() starts the server and listens on stdio.
    # FastMCP handles all JSON-RPC messages automatically.
    if __name__ == "__main__":
        mcp.run()
""")

# Write the server file only if it does not already exist
if not os.path.exists(MCP_SERVER_PATH):
    with open(MCP_SERVER_PATH, "w", encoding="utf-8") as f:
        f.write(MCP_SERVER_CODE)
    print(f"[setup] Created MCP server script: {MCP_SERVER_PATH}")
else:
    print(f"[setup] MCP server script already exists: {MCP_SERVER_PATH}")


# ════════════════════════════════════════════════════════════
# SECTION 3 – Create the MCP Client
# ════════════════════════════════════════════════════════════
# MCPClient wraps the subprocess + JSON-RPC transport.
#
# We pass a command list that launches mcp_server.py using
# the same Python interpreter that is running this script
# (sys.executable).  This guarantees the 'mcp' package we
# installed is visible to the server process.
#
# The stdio transport means:
#   • Our process writes JSON-RPC requests  → server's stdin
#   • Server writes JSON-RPC responses      → our process's stdout
# All of this is handled internally by MCPClient.

print("[setup] Connecting to local MCP server…")

mcp_client = MCPClient(
    lambda: __import__("mcp").client.stdio.stdio_client(
        __import__("mcp").StdioServerParameters(
            command=sys.executable,          # e.g. C:\Python313\python.exe
            args=[MCP_SERVER_PATH],          # the server script to launch
        )
    )
)

# ════════════════════════════════════════════════════════════
# SECTION 4 – Create the Strands Agent with MCP Tools
# ════════════════════════════════════════════════════════════
# We create the Ollama-backed model and, inside the MCPClient
# context manager, ask it to list all tools the server exposes.
# Those tools are then passed directly to the Strands Agent.
#
# The 'with mcp_client:' block keeps the subprocess alive for
# the entire life of the chat loop.  When we exit the block the
# subprocess is cleanly terminated.

ollama_model = OllamaModel(
    host="http://localhost:11434",
    model_id="llama3.2:3b",
)

# ════════════════════════════════════════════════════════════
# SECTION 5 – Interactive Chat Loop  (inside MCP context)
# ════════════════════════════════════════════════════════════
# Everything from agent creation to user interaction happens
# inside the 'with mcp_client:' block so the MCP server
# subprocess stays alive for all tool calls.

print("[setup] Starting MCP context and Strands Agent…\n")

with mcp_client:
    # ── Step A: Discover tools from the MCP server ──────────
    # list_tools_sync() sends a JSON-RPC 'tools/list' request to
    # the server and returns Strands-compatible tool objects.
    mcp_tools = mcp_client.list_tools_sync()

    # ── Step B: Build the agent with those tools ─────────────
    agent = Agent(
        model=ollama_model,
        tools=mcp_tools,               # MCP tools injected here
        system_prompt=(
            "You are a helpful assistant with access to MCP tools.\n\n"
            "Available MCP tools:\n"
            "  • add_numbers      – add two numbers\n"
            "  • multiply_numbers – multiply two numbers\n"
            "  • get_current_time – get today's date and time\n"
            "  • reverse_string   – reverse any string\n"
            "  • word_count       – count words in a sentence\n\n"
            "Always use the appropriate tool instead of guessing the answer."
        ),
    )

    # ── Step C: Print the welcome banner ─────────────────────
    print("=" * 60)
    print("  MCP Chatbot  –  Strands SDK + Ollama (llama3.2:3b)")
    print("=" * 60)
    print(f"  MCP tools loaded: {len(mcp_tools)}")
    for t in mcp_tools:
        # Each tool object has a .tool_name or .name attribute
        name = getattr(t, "tool_name", getattr(t, "name", str(t)))
        print(f"    ✅ {name}")
    print()
    print("  Example prompts to try:")
    print("  • 'What is 42 plus 58?'")
    print("  • 'Multiply 7 by 13'")
    print("  • 'What time is it?'")
    print("  • 'Reverse the word \"hello\"'")
    print("  • 'How many words are in: the quick brown fox?'")
    print("  • 'list tools'   ← show available MCP tools")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    # ── Step D: The chat loop ─────────────────────────────────
    while True:
        # Read user input
        user_input = input("\nYou: ").strip()

        # Exit condition
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # Skip blank lines
        if not user_input:
            continue

        # Special command: list all available MCP tools
        if user_input.lower() in ["list tools", "tools", "what tools"]:
            print("\n🔧 Available MCP tools:")
            for t in mcp_tools:
                name = getattr(t, "tool_name", getattr(t, "name", str(t)))
                print(f"  • {name}")
            continue

        # ── Send the message to the agent ────────────────────
        # The agent inspects the user message, decides if a tool
        # is needed, calls the MCP server via JSON-RPC, and
        # returns a final natural-language response.
        print("\nAgent: ", end="", flush=True)
        agent(user_input)
