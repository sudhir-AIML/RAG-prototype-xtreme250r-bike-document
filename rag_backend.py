import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def load_and_process_pdf(pdf_path):
    """
    Loads a PDF file and splits it into chunks.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200, length_function=len
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks):
    """
    Creates a FAISS vector store from text chunks using HuggingFace embeddings.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def get_rag_chain(vector_store):
    """
    Creates a RetrievalQA chain using Google Gemini and the vector store.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", google_api_key=api_key, temperature=0.3
    )
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    # Template for generating a standalone question from history + new question
    condense_question_prompt_template = """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question, in its original language.
    
    Chat History:
    {chat_history}
    Follow Up Input: {question}
    Standalone question:"""
    
    CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(condense_question_prompt_template)
    
    # Template for answering the question
    qa_prompt_template = """You are a Smart AI Agent and expert on the Hero Xtreme 250R bike. You have deep knowledge of the document provided.
    Use the following context to answer the user's question. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    Keep the answer conversational but concise.
    
    Context: {context}
    
    Question: {question}
    
    Answer:"""
    
    QA_PROMPT = PromptTemplate(
        template=qa_prompt_template, input_variables=["context", "question"]
    )
    
    # Conversational Chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        verbose=True
    )
    
    return chain
