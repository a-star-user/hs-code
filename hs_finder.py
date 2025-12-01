import streamlit as st
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# --- Page Configuration ---
st.set_page_config(page_title="AI HS Code Finder", layout="wide")

# --- Sidebar for Configuration ---
with st.sidebar:
    st.title("🔧 Configuration")
    api_key = st.text_input("Enter Google Gemini API Key", type="password")
    st.markdown("[Get your API key here](https://aistudio.google.com/app/apikey)")
    
    st.divider()
    st.info("Upload your 'INDIAN CUSTOMS TARIFFS.pdf' on the right to begin.")

# --- Main Interface ---
st.title("🚢 Indian Customs HS Code Finder")
st.markdown("paste a product description below to find the perfect HS Code based on the Indian Customs Tariff.")

# --- Functions ---

def get_pdf_text_chunks(pdf_docs):
    """Reads PDF and splits it into searchable chunks"""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    # In Streamlit, uploaded files are bytes. We need to save temp to read with PyPDFLoader
    # or use a bytes reader. For robustness with complex PDFs, saving temp is safer.
    
    all_docs = []
    for uploaded_file in pdf_docs:
        with open(f"temp_{uploaded_file.name}", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        loader = PyPDFLoader(f"temp_{uploaded_file.name}")
        docs = loader.load()
        chunks = text_splitter.split_documents(docs)
        all_docs.extend(chunks)
        
        # Cleanup temp file
        os.remove(f"temp_{uploaded_file.name}")
        
    return all_docs

def get_vector_store(text_chunks, api_key):
    """Creates a searchable index of the PDF"""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_documents(text_chunks, embedding=embeddings)
    return vector_store

def get_conversational_chain(api_key):
    """Setup the AI Logic"""
    
    # Specific Prompt for HS Code Finding
    prompt_template = """
    You are an expert Indian Customs House Agent (CHA) with 20 years of experience in classification.
    
    Your task is to find the HS CODE for the following Product Description provided by the user.
    
    1. FIRST, analyze the Product Description. If it is too vague, too short (less than 3 words), or does not describe a physical product clearly, reply ONLY with: "INSUFFICIENT DETAIL: Please provide more specific details about the product material, usage, or composition."
    
    2. If the description is sufficient, use the provided CONTEXT (which is the Indian Customs Tariff) to find the best match.
    
    3. FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
    
    **Recommended HS Code:** [Code]
    **Description:** [Tariff Description]
    
    **Reasoning:**
    [Explain clearly why this code fits based on the General Rules of Interpretation (GRI). Mention specific keywords from the tariff that matched.]
    
    **Alternative/Confusing Codes:**
    * [Alternative Code]: [Why it might be considered but why it was rejected]
    
    CONTEXT (Tariff):
    {context}
    
    USER PRODUCT DESCRIPTION:
    {question}
    
    Answer:
    """
    
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, google_api_key=api_key)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# --- App Layout ---

uploaded_file = st.file_uploader("1. Upload Customs Tariff PDF", type="pdf", accept_multiple_files=True)
product_desc = st.text_area("2. Paste Product Description (Invoice text)", height=100, placeholder="e.g. 'Polyester knitted fabric, dyed, GSM 250'")

if st.button("Find HS Code"):
    if not api_key:
        st.error("Please enter your API Key in the sidebar.")
    elif not uploaded_file:
        st.error("Please upload the Customs Tariff PDF document.")
    elif not product_desc:
        st.warning("Please enter a product description.")
    else:
        with st.spinner("Scanning Tariff Document... (This happens once per session)"):
            # In a real app, you would persist the vector store so you don't re-process the PDF every time.
            # For this standalone tool, we process on the fly.
            if 'vector_store' not in st.session_state:
                text_chunks = get_pdf_text_chunks(uploaded_file)
                st.session_state.vector_store = get_vector_store(text_chunks, api_key)
                st.success("Tariff Indexed Successfully!")

        with st.spinner("Analyzing Description against Tariff..."):
            # Search the PDF for relevant sections
            docs = st.session_state.vector_store.similarity_search(product_desc, k=5)
            
            # AI Reasoning
            chain = get_conversational_chain(api_key)
            response = chain(
                {"input_documents": docs, "question": product_desc},
                return_only_outputs=True
            )
            
            st.markdown("### 📋 Classification Result")
            st.write(response["output_text"])
            
            with st.expander("View Source Context from PDF"):
                for i, doc in enumerate(docs):
                    st.caption(f"Source {i+1} (Page {doc.metadata.get('page', 'N/A')}):")
                    st.text(doc.page_content[:500] + "...")