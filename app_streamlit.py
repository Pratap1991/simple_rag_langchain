import os
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAI

# Load API key
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")

# Step 1: Read PDF content
def load_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# Step 2: Split text into chunks
def split_text(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_text(text)
    return [Document(page_content=d) for d in docs]

# Step 3: Embed and create vector store
def create_vectorstore(docs):
    embeddings = OpenAIEmbeddings(openai_api_key=openai_key)
    return FAISS.from_documents(docs, embeddings)

# Step 4: RAG Chain Setup
def setup_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever()
    llm = OpenAI(openai_api_key=openai_key)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa_chain

# Streamlit UI
st.set_page_config(page_title="PDF Q&A with LangChain", layout="wide")
st.title("📄 PDF Q&A App using LangChain + OpenAI")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with st.spinner("Processing PDF..."):
        text = load_pdf_text(uploaded_file)
        docs = split_text(text)
        vs = create_vectorstore(docs)
        chain = setup_rag_chain(vs)
        st.success("PDF processed! You can now ask questions.")

    query = st.text_input("Ask a question about the PDF:")
    if query:
        with st.spinner("Getting answer..."):
            result = chain.invoke(query)
            st.write(f"**Answer:** {result['result']}")
