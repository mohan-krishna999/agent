import streamlit as st
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.tools import tool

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


# AI brain
model = ChatOllama(
    model="llama3.2",
    temperature=0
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

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main chat window
st.title("My AI Assistant")
st.caption("Powered by Ollama and LangChain")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Message input
if prompt := st.chat_input("Message your agent..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = agent.invoke({
                    "messages": st.session_state.messages
                })

                reply = result["messages"][-1].content

            st.markdown(reply)

            st.session_state.messages.append({
                "role": "assistant",
                "content": reply
            })

        except Exception as e:
            st.error(f"Agent error: {e}")