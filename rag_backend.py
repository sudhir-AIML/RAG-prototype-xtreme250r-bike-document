import os

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load env variables (api key, etc)
load_dotenv()


def load_and_process_pdf(pdf_path):
    print("Loading PDF file...")
    if not os.path.exists(pdf_path):
        print("Error: PDF file not found!")
        return None

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from PDF.")

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200, length_function=len
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    return chunks


def create_vector_store(chunks):
    print("Creating vector store...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(chunks, embeddings)
    print("Vector store created successfully.")
    return vector_store


def get_rag_chain(vector_store):
    print("Setting up RAG chain...")
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("Error: GOOGLE_API_KEY is missing.")
        return None

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", google_api_key=api_key, temperature=0.3
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    condense_prompt = """Given the chat history and a follow up question, rephrase the follow up question to be a standalone question.
    
    Chat History:
    {chat_history}
    Follow Up Input: {question}
    Standalone question:"""

    CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(condense_prompt)

    qa_prompt = """You are a Smart AI Agent expert on the Hero Xtreme 250R bike.
    Use the following context to answer the question. If you don't know, say you don't know.
    
    Context: {context}
    
    Question: {question}
    
    Answer:"""

    QA_PROMPT = PromptTemplate(
        template=qa_prompt, input_variables=["context", "question"]
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        verbose=True,
    )

    print("RAG chain ready.")
    return chain


if __name__ == "__main__":
    pdf_path = "xtreme_250r.pdf"
    if os.path.exists(pdf_path):
        chunks = load_and_process_pdf(pdf_path)
        if chunks:
            store = create_vector_store(chunks)
            chain = get_rag_chain(store)
            print("Backend test passed!")
    else:
        print("Please place the pdf file to test.")
