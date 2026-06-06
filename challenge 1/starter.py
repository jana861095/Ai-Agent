# ============================================================
# Challenge 1 - Simple AI Agent using Strands SDK + Ollama
# ============================================================

# Step 1: Import the Agent class from the Strands SDK
from strands import Agent

# Step 2: Import the OllamaModel class to connect to a local Ollama model
from strands.models.ollama import OllamaModel

# Step 3: Create an OllamaModel instance
# - host: the address where Ollama is running (default is localhost:11434)
# - model_id: the name of the model you pulled with "ollama pull"
ollama_model = OllamaModel(
    host="http://localhost:11434",
    model_id="llama3.2:3b"
)

# Step 4: Create the Agent using our Ollama model
# The Agent handles the full reasoning/response loop for you
agent = Agent(model=ollama_model)

# Step 5: Start a simple conversation loop so you can chat with the agent
print("=" * 50)
print("  Simple AI Agent - Strands SDK + Ollama")
print("  Type 'exit' or 'quit' to stop")
print("=" * 50)

while True:
    # Get input from the user
    user_input = input("\nYou: ").strip()

    # Exit the loop if the user types exit or quit
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    # Skip empty input
    if not user_input:
        continue

    # Step 6: Send the user's message to the agent and get a response
    # The agent prints the response to the terminal automatically
    print("\nAgent: ", end="", flush=True)
    agent(user_input)
