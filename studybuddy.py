import os
from datetime import date, timedelta
import streamlit as st
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_community.utilities import WikipediaAPIWrapper

# --- PAGE SETUP ---
st.set_page_config(page_title="Study Buddy Agent", page_icon="📚")
st.title("📚 Study Buddy Agent")
st.write("Ask me to explain any topic using Wikipedia or check your upcoming exam dates!")

# --- SIDEBAR API KEY ---
api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password",
    value=os.environ.get("GROQ_API_KEY", ""),
)
if not api_key:
    st.warning("👈 Please enter your GROQ_API_KEY in the sidebar to start.")
    st.stop()

# --- TOOL 1: WIKIPEDIA ---
wikipedia = WikipediaAPIWrapper()

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia to explain a topic, concept, person or event the student wants to learn."""
    return wikipedia.run(query)

# --- TOOL 2: CUSTOM EXAM DATESHEET ---
today = date.today()
exam_datesheet = {
    "math": today + timedelta(days=5),
    "science": today + timedelta(days=9),
    "english": today + timedelta(days=12),
    "computer science": today + timedelta(days=15),
}

@tool
def get_exam_info(subject: str) -> str:
    """Get the exam date and the number of days left for a school subject. Use this when the student asks about their exams."""
    subject = subject.lower()
    if subject in exam_datesheet:
        exam_date = exam_datesheet[subject]
        days_left = (exam_date - today).days
        return f"{subject.title()} exam is on {exam_date.strftime('%A, %d %B')}, which is {days_left} days from today."
    return f"No exam found for {subject}."

# --- INITIALIZE LLM & AGENT ---
@st.cache_resource
def load_agent(groq_api_key: str):
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=groq_api_key,
    )
    return create_agent(
        model=llm,
        tools=[wikipedia_search, get_exam_info],
        system_prompt="You are Study Buddy, a friendly assistant for school students. Help them learn topics and keep track of their exams.",
    )

agent = load_agent(api_key)

# --- CHAT MEMORY & UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "tools" in msg:
            st.caption(f"🛠️ Tools used: {msg['tools']}")

if question := st.chat_input("Ask a study question or check an exam date..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.invoke({"messages": [{"role": "user", "content": question}]})

            tools_used = []
            for message in result["messages"]:
                if message.type == "ai" and message.tool_calls:
                    for call in message.tool_calls:
                        tools_used.append(call["name"])

            tools_text = ", ".join(tools_used) if tools_used else "None (LLM answered by itself)"
            answer = result["messages"][-1].content

            st.markdown(answer)
            st.caption(f"🛠️ Tools used: {tools_text}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "tools": tools_text,
            })