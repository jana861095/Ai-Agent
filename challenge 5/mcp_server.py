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
    """Add two numbers together and return the result."""
    result = a + b
    return f"{a} + {b} = {result}"


# ── Tool 2: Multiply Numbers ─────────────────────────────
@mcp.tool()
def multiply_numbers(a: float, b: float) -> str:
    """Multiply two numbers and return the result."""
    result = a * b
    return f"{a} × {b} = {result}"


# ── Tool 3: Get Current Time ─────────────────────────────
@mcp.tool()
def get_current_time() -> str:
    """Return the current date and time."""
    now = datetime.now()
    return now.strftime("Today is %A, %B %d, %Y. The time is %I:%M %p.")


# ── Tool 4: Reverse String ───────────────────────────────
@mcp.tool()
def reverse_string(text: str) -> str:
    """Reverse the characters in a string."""
    return f'Reversed: "{text[::-1]}"'


# ── Tool 5: Word Count ───────────────────────────────────
@mcp.tool()
def word_count(sentence: str) -> str:
    """Count the number of words in a sentence."""
    count = len(sentence.split())
    return f'The sentence has {count} word{"s" if count != 1 else ""}.'


# ── Entry point ──────────────────────────────────────────
# run() starts the server and listens on stdio.
# FastMCP handles all JSON-RPC messages automatically.
if __name__ == "__main__":
    mcp.run()
