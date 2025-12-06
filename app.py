import streamlit as st
import os
import asyncio
from rag_backend import load_and_process_pdf, create_vector_store, get_rag_chain

st.set_page_config(page_title="Smart AI Agent", layout="wide")

try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

st.title("🧠 Smart AI Agent - Hero Xtreme 250R")

with st.sidebar:
    st.header("Settings")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        user_input = st.text_input("Enter Google Gemini API Key", type="password")
        if user_input:
            os.environ["GOOGLE_API_KEY"] = user_input
            api_key = user_input
            st.success("Key saved!")
        else:
            st.warning("We need a key to run.")
            st.stop()
    else:
        st.success("API Key is ready.")

    st.markdown("---")
    if st.button("Reload PDF"):
        st.cache_resource.clear()
        st.experimental_rerun()

PDF_FILE = "xtreme_250r.pdf"


@st.cache_resource
def setup_agent():
    with st.spinner("Setting up the AI Agent..."):
        if not os.path.exists(PDF_FILE):
            st.error("PDF file missing!")
            return None

        chunks = load_and_process_pdf(PDF_FILE)
        store = create_vector_store(chunks)
        chain = get_rag_chain(store)
        return chain


agent_chain = setup_agent()

if agent_chain:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask me about the bike...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        history_tuples = []
        msgs = st.session_state.messages
        for i in range(0, len(msgs) - 1, 2):
            if i + 1 < len(msgs):
                history_tuples.append((msgs[i]["content"], msgs[i + 1]["content"]))

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = agent_chain.invoke(
                        {"question": user_query, "chat_history": history_tuples}
                    )
                    answer = resp["answer"]

                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                    with st.expander("References"):
                        docs = resp.get("source_documents", [])
                        for idx, doc in enumerate(docs):
                            st.write(f"Ref {idx+1}: {doc.page_content[:150]}...")

                except Exception as e:
                    st.error(f"Something went wrong: {e}")
