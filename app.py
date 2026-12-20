import streamlit as st
import os
import hashlib
from io import BytesIO

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb


# =====================================
# 1. CONFIGURATION
# =====================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

db = chromadb.PersistentClient(
    path="./chatbot_db"
)

collection = db.get_or_create_collection(
    name="documents"
)


# =====================================
# 2. STREAMLIT PAGE
# =====================================

st.set_page_config(
    page_title="Nexora AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Nexora AI Assistant")

st.caption(
    "Your intelligent AI assistant for chatting "
    "and document question answering."
)


# =====================================
# 3. SESSION MANAGEMENT
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_id" not in st.session_state:
    st.session_state.document_id = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =====================================
# 4. GEMINI EMBEDDINGS
# =====================================

def get_embedding(text, task_type):

    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return response.embeddings[0].values


# =====================================
# 5. PDF TEXT EXTRACTION
# =====================================

def extract_pdf(uploaded_file):

    reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""
        text += "\n"

    if not text.strip():
        raise ValueError(
            "The PDF contains no readable text."
        )

    return text


# =====================================
# 6. TEXT CHUNKING
# =====================================

def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_text(text)


# =====================================
# 7. STORE DOCUMENT IN CHROMADB
# =====================================

def store_document(chunks, document_id):

    collection.delete(
        where={"document_id": document_id}
    )

    for i, chunk in enumerate(chunks):

        embedding = get_embedding(
            chunk,
            "RETRIEVAL_DOCUMENT"
        )

        collection.add(
            ids=[f"{document_id}_{i}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{
                "document_id": document_id
            }]
        )

    return len(chunks)


# =====================================
# 8. RETRIEVE RELEVANT CONTEXT
# =====================================

def retrieve_context(question, document_id):

    query_embedding = get_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        where={"document_id": document_id}
    )

    documents = results.get("documents", [[]])[0]

    return "\n\n".join(documents)


# =====================================
# 9. SIDEBAR - PDF UPLOAD
# =====================================

with st.sidebar:

    st.header("📄 Upload Your Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file is not None:

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if file_hash != st.session_state.document_id:

            with st.spinner("Processing PDF..."):

                try:

                    pdf_text = extract_pdf(
                        uploaded_file
                    )

                    chunks = split_text(pdf_text)

                    count = store_document(
                        chunks,
                        file_hash
                    )

                    st.session_state.document_id = file_hash

                    st.session_state.document_name = (
                        uploaded_file.name
                    )

                    st.success(
                        "PDF uploaded successfully!"
                    )

                    st.write("Total chunks:", count)

                except Exception as e:

                    st.error(f"PDF Error: {e}")

    if st.session_state.document_name:

        st.info(
            "Active PDF: "
            + st.session_state.document_name
        )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()

    if st.button("Remove PDF"):

        st.session_state.document_id = None
        st.session_state.document_name = None

        st.rerun()


# =====================================
# 10. DISPLAY CHAT HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# 11. USER QUESTION
# =====================================

question = st.chat_input(
    "Ask me anything..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        placeholder = st.empty()

        full_response = ""

        try:

            # RAG MODE
            if st.session_state.document_id:

                context = retrieve_context(
                    question,
                    st.session_state.document_id
                )

                prompt = f"""
                You are a helpful document assistant.

                Answer using the provided document context.

                If the answer is not present in the
                context, clearly say so.

                DOCUMENT CONTEXT:
                {context}

                USER QUESTION:
                {question}
                """

            # NORMAL CHAT MODE
            else:

                prompt = question

            # STREAMING RESPONSE
            response = client.models.generate_content_stream(
                model=MODEL,
                contents=prompt
            )

            for chunk in response:

                if chunk.text:

                    full_response += chunk.text

                    placeholder.markdown(
                        full_response + "▌"
                    )

            placeholder.markdown(full_response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:

            st.error(f"AI Error: {e}")