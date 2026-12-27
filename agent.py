from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.tools import tool


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers together."""
    return a + b


model = ChatOllama(model="llama3.2", temperature=0)

agent = create_agent(
    model=model,
    tools=[add_numbers],
    system_prompt="You are a helpful assistant. Use the calculator tool for addition."
)

print("Agent is ready! Type exit to stop.")

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    result = agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })

    print("Agent:", result["messages"][-1].content)