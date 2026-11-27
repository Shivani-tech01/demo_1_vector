
import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from rag_pipeline import (
    initialize_models,
    load_pdf,
    split_documents,
    create_vector_database,
    ask_question
)


# --------------------------------------------------
# STEP 1: APP CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# STEP 2: GET API KEY
# --------------------------------------------------

def get_api_key():

    # Local development: read from .env
    key = os.getenv("GOOGLE_API_KEY")

    # Cloud deployment: read Streamlit secrets
    if not key:
        try:
            key = st.secrets["GOOGLE_API_KEY"]
        except (KeyError, FileNotFoundError):
            key = None

    return key


api_key = get_api_key()

if not api_key:
    st.error(
        "Google API key is missing. "
        "Add GOOGLE_API_KEY to your .env file "
        "or deployment secrets."
    )
    st.stop()


# --------------------------------------------------
# STEP 3: INITIALIZE SESSION STATE
# --------------------------------------------------

if "db" not in st.session_state:
    st.session_state.db = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# --------------------------------------------------
# STEP 4: INITIALIZE GEMINI
# --------------------------------------------------

model_name = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
)

if not st.session_state.llm:

    try:
        with st.spinner("Initializing Gemini AI..."):

            embeddings, llm = initialize_models(
                api_key,
                model_name
            )

            st.session_state.embeddings = embeddings
            st.session_state.llm = llm

    except Exception as e:
        st.error(f"Model initialization failed: {e}")
        st.stop()


# --------------------------------------------------
# STEP 5: WEBSITE HEADER
# --------------------------------------------------

st.title("📚 DocuMind AI")

st.markdown(
    """
    ### Chat with your documents using Artificial Intelligence.

    Upload a PDF, ask questions, and get answers
    based on the information in your document.
    """
)

st.divider()


# --------------------------------------------------
# STEP 6: SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.write("**AI Model:**")
    st.caption(model_name)

    st.write("**Vector Database:**")
    st.caption("ChromaDB")

    st.write("**Embedding Model:**")
    st.caption("Gemini Embedding")

    st.divider()

    if st.button("🗑️ Clear chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset document", use_container_width=True):

        st.session_state.db = None
        st.session_state.messages = []
        st.session_state.processed_file = None

        st.rerun()


# --------------------------------------------------
# STEP 7: PDF UPLOAD
# --------------------------------------------------

st.subheader("📄 Upload your document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    st.info(f"Selected: {uploaded_file.name}")

    if st.button("🚀 Process PDF", type="primary"):

        if uploaded_file.size == 0:
            st.error("The uploaded file is empty.")

        elif uploaded_file.size > 15 * 1024 * 1024:
            st.error("Please upload a PDF smaller than 15 MB.")

        else:

            temp_path = None

            try:

                with st.spinner("Processing your PDF..."):

                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getbuffer())
                        temp_path = temp_file.name

                    # Load PDF
                    pages = load_pdf(temp_path)

                    # Split into chunks
                    chunks = split_documents(pages)

                    # Generate embeddings and store in ChromaDB
                    db = create_vector_database(
                        chunks,
                        st.session_state.embeddings
                    )

                    # Save processed database
                    st.session_state.db = db

                    st.session_state.messages = []

                    st.session_state.processed_file = (
                        uploaded_file.name
                    )

                st.success(
                    f"Success! Read {len(pages)} pages "
                    f"and created {len(chunks)} chunks."
                )

            except Exception as e:

                st.session_state.db = None
                st.error(f"PDF processing failed: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# --------------------------------------------------
# STEP 8: CHAT INTERFACE
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask your document")


if st.session_state.db is None:

    st.info(
        "Please upload and process a PDF "
        "before asking questions."
    )

else:

    st.success(
        f"Connected to: {st.session_state.processed_file}"
    )

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("📖 View sources"):
                    for source in message["sources"]:
                        st.write(source)

    # Accept user question
    question = st.chat_input(
        "Ask anything about your document..."
    )

    if question:

        # Keep previous conversation for context
        history = st.session_state.messages[-6:].copy()

        # Display and save user question
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your document and generating answer..."
            ):

                try:

                    answer, documents = ask_question(
                        db=st.session_state.db,
                        question=question,
                        llm=st.session_state.llm,
                        chat_history=history
                    )

                    st.markdown(answer)

                    # Collect source pages
                    source_pages = sorted({
                        doc.metadata.get("page", 0) + 1
                        for doc in documents
                    })

                    sources = [
                        f"{st.session_state.processed_file} "
                        f"— Page {page}"
                        for page in source_pages
                    ]

                    if sources:

                        with st.expander("📖 View sources"):
                            for source in sources:
                                st.write(source)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    error_message = (
                        f"Sorry, something went wrong: {e}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })


# --------------------------------------------------
# STEP 9: FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "DocuMind AI | Built using Python, LangChain, "
    "ChromaDB and Google Gemini."
)
