import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="Vortixa AI | Clinic Assistant",
    layout="wide"
)

# Custom Vortixa Brand Styling
st.markdown("""
<style>
    .stApp {
        background-color: #1A050A;
        color: #FFFFFF;
    }
    .stButton>button {
        background-color: #5E0B1D;
        color: #FFFFFF;
        border: 1px solid #F3C7CC;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #7A1228;
        border-color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

api_key = st.secrets["GOOGLE_API_KEY"].strip()

@st.cache_resource
def setup_chatbot():
    loader = PyPDFLoader("clinic_info.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)
    
    # Fast Google Cloud Embeddings (2-second responses)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    
    # Natural Front-Desk Prompt (No robotic "Based on context" lines)
    prompt_template = """You are a polite, helpful front-desk assistant for Hyderabad dental clinics.
Answer the patient's question directly and naturally using ONLY the clinic information below.
Do NOT say "Based on the provided context" or mention any document. If the answer is not listed, politely say you don't have that detail right now and invite them to use the Human Handoff form on the left for a callback.

Clinic Information:
{context}

Patient Question: {question}
Helpful Answer:"""

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0,
        google_api_key=api_key
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        chain_type_kwargs={"prompt": PROMPT}
    )
    return qa_chain

qa = setup_chatbot()

# Initialize session states
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Assalam-o-Alaikum. I am your 24/7 AI Clinic Assistant powered by **Vortixa**. Ask me about timings, fees, or addresses of Hyderabad dental clinics, or request a front-desk callback from the sidebar."}
    ]

if "leads" not in st.session_state:
    st.session_state.leads = []

# Sidebar: Human Handoff & Appointment Booking
with st.sidebar:
    st.markdown("### Human Handoff & Callback")
    st.caption("Need a doctor's callback or want to book an appointment? Leave your details below:")
    
    with st.form("callback_form", clear_on_submit=True):
        patient_name = st.text_input("Patient Name")
        patient_phone = st.text_input("WhatsApp Number (e.g., 0300-1234567)")
        clinic_choice = st.selectbox(
            "Select Clinic",
            [
                "Royal Dental Clinic (Qasimabad)",
                "The City Dental Clinic (Saddar)",
                "Fatima Dental Care Clinic",
                "Dr Munesh Kumar Dental Care",
                "Dr Shaheer Dental Clinic"
            ]
        )
        patient_note = st.text_input("Query / Preferred Time")
        submitted = st.form_submit_button("Request Front-Desk Callback")
        
        if submitted:
            if patient_name and patient_phone:
                st.session_state.leads.append({
                    "Time": datetime.now().strftime("%I:%M %p"),
                    "Name": patient_name,
                    "WhatsApp": patient_phone,
                    "Clinic": clinic_choice,
                    "Note": patient_note
                })
                st.success("Sent to front desk. Our team will contact you via WhatsApp shortly.")
            else:
                st.warning("Please enter your name and WhatsApp number.")

    if st.session_state.leads:
        st.markdown("---")
        st.markdown("#### Captured Leads (Reception View)")
        st.dataframe(pd.DataFrame(st.session_state.leads), hide_index=True)

# Main Chat Area
st.title("24/7 AI Clinic Support & Lead Assistant")
st.caption("Built by **Vortixa AI** | Verified Hyderabad Clinic Directory")

# 1-Click Sample Question Buttons
st.markdown("**Quick sample queries:**")
col1, col2, col3 = st.columns(3)
sample_prompt = None

with col1:
    if st.button("Royal Dental Clinic timings"):
        sample_prompt = "What are the timings and address of Royal Dental Clinic?"
with col2:
    if st.button("Dr Munesh Kumar consultation fee"):
        sample_prompt = "What is the consultation fee and address for Dr Munesh Kumar Dental Care?"
with col3:
    if st.button("The City Dental Clinic address"):
        sample_prompt = "What is the address and phone number of The City Dental Clinic?"

st.markdown("---")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Ask about timings, fees, locations, or services...")
prompt = sample_prompt if sample_prompt else user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking clinic records..."):
            response = qa.invoke(prompt)
            answer = response["result"]
            full_reply = f"{answer}\n\n*Need to book an appointment or ask something not listed? Use the **Human Handoff** form on the left for a front-desk callback.*"
            st.markdown(full_reply)
            st.session_state.messages.append({"role": "assistant", "content": full_reply})
