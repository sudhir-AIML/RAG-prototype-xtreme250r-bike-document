import streamlit as st
import os
import shutil
import asyncio
import sys
from rag_backend import load_and_process_pdf, create_vector_store, get_rag_chain

# Fix for "There is no current event loop" error
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

st.set_page_config(page_title="Smart AI Agent", layout="wide")

st.title("🧠 Smart AI Agent - Hero Xtreme 250R")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        user_api_key = st.text_input("Enter Google Gemini API Key", type="password")
        if user_api_key:
            os.environ["GOOGLE_API_KEY"] = user_api_key
            api_key = user_api_key
        else:
            st.warning("Please provide a Google API Key to continue.")
            st.stop()
    else:
        st.success("API Key found in environment.")

    st.markdown("---")
    resync_button = st.button("Re-process PDF")

# Main content
DEFAULT_PDF = "xtreme_250r.pdf"


@st.cache_resource
def initialize_chatbot(pdf_path):
    with st.spinner("Processing PDF and Initializing Agent..."):
        chunks = load_and_process_pdf(pdf_path)
        vector_store = create_vector_store(chunks)
        chain = get_rag_chain(vector_store)
        return chain


if resync_button:
    st.cache_resource.clear()

if os.path.exists(DEFAULT_PDF):
    try:
        qa_chain = initialize_chatbot(DEFAULT_PDF)

        # Initialize chat history for UI
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat messages from history on app rerun
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Accept user input
        if prompt := st.chat_input("Ask me anything about the Hero Xtreme 250R"):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            # Display user message in chat message container
            with st.chat_message("user"):
                st.markdown(prompt)

            # Convert chat history for LangChain
            # Expects list of (question, answer) tuples
            chat_history = []
            for i in range(0, len(st.session_state.messages) - 1, 2):
                if i + 1 < len(st.session_state.messages):
                    user_msg = st.session_state.messages[i]
                    ai_msg = st.session_state.messages[i + 1]
                    if user_msg["role"] == "user" and ai_msg["role"] == "assistant":
                        chat_history.append((user_msg["content"], ai_msg["content"]))

            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        # ConversationalRetrievalChain expects "question" and "chat_history"
                        response = qa_chain.invoke(
                            {"question": prompt, "chat_history": chat_history}
                        )
                        result = response[
                            "answer"
                        ]  # Output key is 'answer' for ConversationalRetrievalChain

                        st.markdown(result)
                        # Add assistant response to chat history
                        st.session_state.messages.append(
                            {"role": "assistant", "content": result}
                        )

                        # Show sources (optional)
                        with st.expander("View Context & Sources"):
                            for i, doc in enumerate(
                                response.get("source_documents", [])
                            ):
                                st.markdown(
                                    f"**Source {i+1}**: {doc.page_content[:200]}..."
                                )

                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")

    except Exception as e:
        st.error(f"Failed to initialize chatbot: {str(e)}")
else:
    st.error(f"Default PDF '{DEFAULT_PDF}' not found in the directory.")
