import streamlit as st
import os
import tempfile
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- PAGE CONFIG ---
st.set_page_config(page_title="DocuMind", page_icon="🧠")
st.title("🧠 DocuMind: Cloud Edition")

# --- SIDEBAR: API KEY ---
# We use a sidebar input so you don't have to hardcode keys in public code
with st.sidebar:
    st.header("Settings")
    google_api_key = st.text_input("Enter Google API Key", type="password")
    st.markdown("[Get a Key Here](https://aistudio.google.com/app/apikey)")

# --- 1. SETUP THE BRAIN (Cached) ---
# We cache this so it doesn't reload every time you click a button
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def get_llm(api_key):
    return ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        google_api_key=api_key,
        temperature=0.3
    )

# --- 2. FILE PROCESSING ---
def process_pdf(uploaded_file):
    # Create a temporary file because PyPDFLoader needs a real path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    
    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # Clean up temp file
    os.remove(tmp_path)
    return chunks

# --- 3. VECTOR DB SETUP ---
# In Streamlit Cloud, we can't save to disk easily, so we keep the DB in memory for the session
def create_vector_db(chunks, embedding_model):
    return Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_model,
        # We don't provide a persist_directory, so it stays in RAM (ephemeral)
    )

# --- MAIN APP LOGIC ---

if not google_api_key:
    st.warning("⚠️ Please enter your Google API Key in the sidebar to start.")
    st.stop()

# Initialize Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize Vector DB in Session State
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# UI: File Uploader
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file and st.session_state.vector_db is None:
    with st.spinner("Processing PDF... (This runs on the Cloud!)"):
        # Load Models
        embed_model = get_embedding_model()
        
        # Process PDF
        chunks = process_pdf(uploaded_file)
        
        # Create DB
        st.session_state.vector_db = create_vector_db(chunks, embed_model)
        
        st.success("PDF Processed! You can now chat.")

# UI: Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    # Show User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Answer
    if st.session_state.vector_db:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # 1. Retrieve
                retriever = st.session_state.vector_db.as_retriever(search_kwargs={"k": 3})
                docs = retriever.invoke(prompt)
                context_text = "\n\n".join([doc.page_content for doc in docs])
                
                # 2. Augmented Prompt
                full_prompt = f"""
                You are a helpful assistant. Answer based ONLY on the context below.
                
                Context:
                {context_text}
                
                Question: 
                {prompt}
                """
                
                # 3. Generate
                llm = get_llm(google_api_key)
                response = llm.invoke(full_prompt)
                
                # 4. Display
                st.markdown(response.content)
                
                # Add Sources
                unique_sources = list(set([doc.page_content[:100] + "..." for doc in docs]))
                st.markdown("---")
                st.markdown("**Sources:**")
                for s in unique_sources:
                    st.caption(s)
                
                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": response.content})
    else:

        st.error("Please upload a PDF first!")
