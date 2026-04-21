"""
capstone_streamlit.py — PhysicsGuru: B.Tech Engineering Physics Study Buddy
Run: streamlit run capstone_streamlit.py
"""

import streamlit as st
import uuid
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="PhysicsGuru — Physics Study Buddy",
    page_icon="⚛️",
    layout="centered"
)

st.title("⚛️ PhysicsGuru")
st.caption("Your B.Tech Engineering Physics Study Buddy — powered by LangGraph + Groq")

# ── Load agent (cached — runs only once per session) ───────────────────────────
@st.cache_resource
def load_agent():
    from agent import make_agent, DOCUMENTS
    app, embedder, collection = make_agent()
    topics = [d["topic"] for d in DOCUMENTS]
    return app, embedder, collection, topics

try:
    agent_app, embedder, collection, kb_topics = load_agent()
    st.success(f"✅ Knowledge base loaded — {collection.count()} documents ready")
except Exception as e:
    st.error(f"❌ Failed to load agent: {e}")
    st.info("Make sure your GROQ_API_KEY is set in the .env file and all packages are installed.")
    st.stop()

# ── Session state initialisation ───────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📚 About PhysicsGuru")
    st.write(
        "PhysicsGuru is an intelligent Study Buddy for B.Tech 1st and 2nd year "
        "Engineering Physics students. It answers concept questions from the course "
        "syllabus, helps with formulas and derivations, and uses web search for "
        "topics beyond its knowledge base."
    )

    st.divider()
    st.write("**🔬 Topics Covered:**")
    for topic in kb_topics:
        st.write(f"• {topic}")

    st.divider()
    st.write("**🛠️ Tools Available:**")
    st.write("• 📅 Date & Time (exam countdowns)")
    st.write("• 🌐 DuckDuckGo Web Search")

    st.divider()
    st.caption(f"Session ID: `{st.session_state.thread_id}`")

    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()

# ── Display conversation history ───────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a Physics question..."):
    # Show user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Run agent and show response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer = result.get("answer", "Sorry, I could not generate an answer.")

        st.write(answer)

        # Show metadata (faithfulness, route, sources)
        faith   = result.get("faithfulness", 0.0)
        route   = result.get("route", "")
        sources = result.get("sources", [])

        meta_parts = []
        if faith > 0:
            meta_parts.append(f"Faithfulness: {faith:.2f}")
        if route:
            meta_parts.append(f"Route: {route}")
        if sources:
            meta_parts.append(f"Sources: {', '.join(sources)}")
        if meta_parts:
            st.caption(" | ".join(meta_parts))

    st.session_state.messages.append({"role": "assistant", "content": answer})
