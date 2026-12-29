import sympy as sp
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.tools import tool


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def subtract_numbers(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


@tool
def divide_numbers(a: int, b: int) -> str:
    """Divide a by b."""
    if b == 0:
        return "Division by zero is undefined."
    return str(sp.Rational(a, b))


@tool
def power_number(base: int, exponent: int) -> str:
    """Calculate an integer raised to an integer power."""
    if abs(exponent) > 100 or abs(base) > 10**10:
        return "Numbers are too large."
    if base == 0 and exponent <= 0:
        return "This power is undefined."
    return str(sp.Integer(base) ** exponent)


@tool
def solve_equation(a: int, b: int, c: int) -> str:
    """Solve a*x**2 + b*x + c = 0."""
    x = sp.symbols("x")
    if a == b == c == 0:
        return "Every value of x is a solution."
    return str(sp.solve(a*x**2 + b*x + c, x))


@tool
def differentiate(a: int, b: int, c: int) -> str:
    """Differentiate a*x**2 + b*x + c with respect to x."""
    x = sp.symbols("x")
    return str(sp.diff(a*x**2 + b*x + c, x))


@tool
def integrate(a: int, b: int, c: int) -> str:
    """Integrate a*x**2 + b*x + c with respect to x."""
    x = sp.symbols("x")
    return f"{sp.integrate(a*x**2 + b*x + c, x)} + C"


model = ChatOllama(model="llama3.2", temperature=0)

agent = create_agent(
    model=model,
    tools=[
        add_numbers,
        multiply_numbers,
        subtract_numbers,
        divide_numbers,
        power_number,
        solve_equation,
        differentiate,
        integrate
    ],
    system_prompt=(
        "You are a helpful math assistant. "
        "Use the provided tools when applicable."
    )
)

print("Agent is ready! Type exit to stop.")

messages = []

print("Agent is ready! Type exit to stop.")

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    new_messages = messages + [
        {"role": "user", "content": question}
    ]

    try:
        result = agent.invoke({"messages": new_messages})

        messages = result["messages"]

        print("Agent:", messages[-1].content)

    except Exception as e:
        print("Error:", e)