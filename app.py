import streamlit as st
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.tools import tool
import sympy as sp

# Page design
st.set_page_config(
    page_title="My AI Agent",
    page_icon="🤖",
    layout="centered"
)

# Agent tools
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
    """Calculate an integer raised to a power."""
    if abs(exponent) > 100 or abs(base) > 10**10:
        return "Numbers are too large for this tool."
    if base == 0 and exponent <= 0:
        return "This power is undefined."
    return str(sp.Integer(base) ** exponent)


@tool
def solve_equation(a: int, b: int, c: int) -> str:
    """Solve a*x**2 + b*x + c = 0 for x."""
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

# AI brain
model = ChatOllama(
    model="llama3.2",
    temperature=0,
    keep_alive="10m",
    num_predict=64
)
agent = create_agent(
    model=model,
    tools=[add_numbers, multiply_numbers],
    system_prompt="You are a helpful assistant. Use tools for arithmetic."
)

# Sidebar
with st.sidebar:
    st.title("🤖 My AI Agent")
    st.caption("Local model: Llama 3.2")

    if st.button("➕ New Chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main chat window
st.title("My AI Assistant")
st.caption("Powered by Ollama and LangChain")

def aligned_message(role):
    if role == "user":
        _, right = st.columns([2, 3])
        return right.chat_message(role)
    else:
        left, _ = st.columns([3, 2])
        return left.chat_message(role)
for message in st.session_state.messages:
    with aligned_message(message["role"]):
        st.markdown(message["content"])

# Message input
if prompt := st.chat_input("Message your agent..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with aligned_message("user"):
        st.markdown(prompt)

    with aligned_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = agent.invoke({"messages": st.session_state.messages})
                reply = result["messages"][-1].content

            st.markdown(reply)

            st.session_state.messages.append({
                "role": "assistant",
                "content": reply
            })

        except Exception as e:
            st.error(str(e))
            if getattr(e, "body", None):
                st.json(e.body)

