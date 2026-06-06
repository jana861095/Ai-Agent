# ============================================================
# Challenge 2 - Tools Agent using Strands SDK + Ollama
# ============================================================
# This agent has three custom tools:
#   1. Calculator     - evaluates math expressions
#   2. Weather        - returns (simulated) weather for a city
#   3. Age Calculator - calculates age from a birth year

# ── Step 1: Imports ─────────────────────────────────────────
from strands import Agent, tool          # 'tool' decorator turns a function into an agent tool
from strands.models.ollama import OllamaModel
from datetime import datetime            # used by the age calculator


# ── Step 2: Define the tools ────────────────────────────────
# Each function decorated with @tool becomes available to the agent.
# The docstring is critical – the model reads it to decide when to call the tool.

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Supports +, -, *, /, ** (power), and parentheses.
    Example: '(3 + 5) * 2' → '16'
    """
    try:
        # eval is fine here because we restrict it to math operations only
        # We pass empty __builtins__ to prevent any dangerous calls
        allowed_names = {"__builtins__": {}}
        result = eval(expression, allowed_names)
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error evaluating expression '{expression}': {e}"


@tool
def get_weather(city: str) -> str:
    """
    Return the current weather for a given city.
    This is a simulated tool – replace the data dict with a real API call
    (e.g. OpenWeatherMap) when you're ready to go live.
    """
    # Simulated weather database
    weather_data = {
        "new york":    {"condition": "Partly Cloudy", "temp_c": 18, "humidity": 65},
        "london":      {"condition": "Rainy",          "temp_c": 12, "humidity": 82},
        "tokyo":       {"condition": "Sunny",           "temp_c": 25, "humidity": 55},
        "sydney":      {"condition": "Clear",           "temp_c": 22, "humidity": 60},
        "paris":       {"condition": "Overcast",        "temp_c": 15, "humidity": 74},
        "dubai":       {"condition": "Hot and Sunny",   "temp_c": 38, "humidity": 40},
        "toronto":     {"condition": "Snowy",           "temp_c": -3, "humidity": 78},
        "los angeles": {"condition": "Sunny",           "temp_c": 28, "humidity": 45},
    }

    key = city.lower().strip()
    if key in weather_data:
        w = weather_data[key]
        temp_f = round(w["temp_c"] * 9 / 5 + 32, 1)
        return (
            f"Weather in {city.title()}:\n"
            f"  Condition : {w['condition']}\n"
            f"  Temperature: {w['temp_c']}°C / {temp_f}°F\n"
            f"  Humidity  : {w['humidity']}%"
        )
    else:
        available = ", ".join(c.title() for c in weather_data)
        return (
            f"Sorry, no weather data for '{city}'. "
            f"Available cities: {available}."
        )


@tool
def calculate_age(birth_year: int) -> str:
    """
    Calculate a person's current age given their birth year.
    Also tells them how many years until their next milestone birthday (multiples of 10).
    Example: birth_year=1990 → age and next milestone info.
    """
    current_year = datetime.now().year

    if birth_year > current_year:
        return f"Error: Birth year {birth_year} is in the future."
    if birth_year < 1900:
        return f"Error: Birth year {birth_year} seems too far in the past."

    age = current_year - birth_year

    # Next milestone (next multiple of 10 above current age)
    next_milestone = ((age // 10) + 1) * 10
    years_until_milestone = next_milestone - age

    return (
        f"Age Information:\n"
        f"  Birth Year : {birth_year}\n"
        f"  Current Year: {current_year}\n"
        f"  Current Age : {age} years old\n"
        f"  Next Milestone: {next_milestone} years old "
        f"(in {years_until_milestone} year{'s' if years_until_milestone != 1 else ''})"
    )


# ── Step 3: Create the Ollama model ─────────────────────────
ollama_model = OllamaModel(
    host="http://localhost:11434",
    model_id="llama3.2:3b"
)


# ── Step 4: Create the Agent and register all three tools ───
# Pass the tool functions in the 'tools' list.
# The agent will automatically call the right tool based on the user's question.
agent = Agent(
    model=ollama_model,
    tools=[calculator, get_weather, calculate_age],
    system_prompt=(
        "You are a helpful assistant with access to three tools:\n"
        "1. calculator      – use it for any math calculation.\n"
        "2. get_weather     – use it when the user asks about weather in a city.\n"
        "3. calculate_age   – use it when the user provides a birth year and wants to know their age.\n"
        "Always use the appropriate tool instead of guessing the answer."
    )
)


# ── Step 5: Interactive loop ─────────────────────────────────
print("=" * 55)
print("  Tools Agent - Strands SDK + Ollama (llama3.2:3b)")
print("=" * 55)
print("  Try asking:")
print("  • 'What is (123 * 456) + 789?'")
print("  • 'What is the weather in Tokyo?'")
print("  • 'I was born in 1995, how old am I?'")
print("  Type 'exit' or 'quit' to stop.")
print("=" * 55)

while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    if not user_input:
        continue

    print("\nAgent: ", end="", flush=True)
    agent(user_input)
