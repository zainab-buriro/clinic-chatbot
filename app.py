import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
import os

api_key = st.secrets["GOOGLE_API_KEY"].strip()



st.set_page_config(page_title="AI Business Assistant", page_icon="🤖")
st.title("🤖 24/7 AI Customer Support Assistant")
st.write("Ask anything about our services, timings, pricing, or appointments!")
st.info("""
💡 **Demo Knowledge Base (Hyderabad Dental Clinics):**
Fatima Dental Care • The City Dental Clinic • Royal Dental Clinic • Dr Munesh Kumar Dental Care • Dr Shaheer Dental Clinic

**Try asking:**
* *"What are the timings and address of Royal Dental Clinic in Qasimabad?"*
* *"What is the consultation fee for Dr Munesh Kumar Dental Care?"*
""")


@st.cache_resource
def setup_chatbot():
    loader = PyPDFLoader("clinic_info.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0, google_api_key=api_key)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )
    return qa_chain

qa = setup_chatbot()

user_question = st.text_input("Type your question here:")

if user_question:
    with st.spinner("Searching for the answer..."):
        response = qa.invoke(user_question)
        st.success(response["result"])
