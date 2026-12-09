import streamlit as st
import requests


# =========================================================
# Configuration
# =========================================================

API_URL = "http://127.0.0.1:8000"


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Medical Information Assistant",
    page_icon="🩺",
    layout="wide"
)


# =========================================================
# Session state
# =========================================================

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "pdf_filename" not in st.session_state:
    st.session_state.pdf_filename = None


# =========================================================
# Header
# =========================================================

st.title("🩺 Medical Information Assistant")

st.write(
    "Educational medical information assistant "
    "using Machine Learning, Retrieval-Augmented Generation "
    "(RAG) and Large Language Models."
)

st.warning(
    "⚠️ Educational use only. This application does not "
    "provide a medical diagnosis, treatment recommendation, "
    "or replacement for professional medical advice."
)


# =========================================================
# Tabs
# =========================================================

tab0, tab1, tab2, tab3 = st.tabs(
    [
        "🏠 Dashboard",
        "🩺 Symptom Analysis",
        "📄 PDF Question Answering",
        "💬 Medical Chat"
    ]
)


# =========================================================
# TAB 0 — Dashboard
# =========================================================

with tab0:

    st.header("🏠 Project Dashboard")

    st.write(
        "This system combines a machine-learning symptom classifier "
        "with Retrieval-Augmented Generation to provide "
        "evidence-based educational medical information."
    )

    st.divider()

    # -----------------------------------------------------
    # System architecture
    # -----------------------------------------------------

    st.subheader("System Architecture")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Medical Documents",
            "19 PDFs"
        )

    with col2:
        st.metric(
            "Pages Indexed",
            "856"
        )

    with col3:
        st.metric(
            "RAG Chunks",
            "2,997"
        )

    with col4:
        st.metric(
            "Vector Store",
            "FAISS"
        )

    st.divider()

    # -----------------------------------------------------
    # Technology stack
    # -----------------------------------------------------

    st.subheader("Technology Stack")

    stack_col1, stack_col2 = st.columns(2)

    with stack_col1:

        st.markdown(
            """
            **Machine Learning**
            
            - Python
            - Scikit-learn
            - Random Forest
            - Logistic Regression
            - SVM
            - Symptom extraction
            - Confidence estimation
            """
        )

    with stack_col2:

        st.markdown(
            """
            **RAG + LLM**

            - Sentence Transformers
            - FAISS
            - Cross-Encoder reranking
            - Ollama
            - Llama 3.2
            - FastAPI
            - Streamlit
            """
        )

    st.divider()

    # -----------------------------------------------------
    # RAG evaluation
    # -----------------------------------------------------

    st.subheader("📊 RAG Retrieval Evaluation")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Recall@5",
            "88.89%"
        )

    with metric2:
        st.metric(
            "MRR",
            "86.11%"
        )

    with metric3:
        st.metric(
            "Avg Similarity",
            "0.6138"
        )

    with metric4:
        st.metric(
            "Avg Rerank",
            "2.7904"
        )

    st.caption(
        "These metrics evaluate retrieval performance on the "
        "project's evaluation questions. They are not measures "
        "of medical diagnostic accuracy."
    )

    st.divider()

    # -----------------------------------------------------
    # RAG pipeline
    # -----------------------------------------------------

    st.subheader("🔄 RAG Pipeline")

    st.markdown(
        """
        **User Question**

        ↓

        **Sentence Transformer Embedding**

        ↓

        **FAISS Similarity Search**

        ↓

        **Top-K Document Retrieval**

        ↓

        **Cross-Encoder Reranking**

        ↓

        **Llama 3.2 LLM**

        ↓

        **Evidence-Based Educational Answer**

        ↓

        **PDF + Page Sources**
        """
    )

    st.divider()

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------

    st.subheader("✨ System Features")

    feature_col1, feature_col2, feature_col3 = st.columns(3)

    with feature_col1:

        st.markdown(
            """
            ### 🩺 Symptom Analysis

            - Extracts symptoms from natural language
            - ML-based category prediction
            - Model confidence
            - RAG-based medical information
            """
        )

    with feature_col2:

        st.markdown(
            """
            ### 📄 PDF RAG

            - Upload medical PDFs
            - Extract document text
            - Create embeddings
            - Retrieve relevant pages
            - Ask document-specific questions
            """
        )

    with feature_col3:

        st.markdown(
            """
            ### 💬 Medical Chat

            - Multi-turn conversation
            - Session-based history
            - RAG-supported responses
            - Source references
            """
        )

    st.divider()

    st.info(
        "The system is designed as an educational information "
        "assistant. Users should consult qualified healthcare "
        "professionals for diagnosis, treatment, or urgent "
        "medical concerns."
    )


# =========================================================
# TAB 1 — Symptom Analysis
# =========================================================

with tab1:

    st.header("🩺 Describe Your Symptoms")

    question = st.text_area(
        "Enter your symptoms:",
        placeholder=(
            "Example: I feel very tired and "
            "thirsty and I frequently urinate."
        ),
        height=150
    )

    if st.button(
        "Analyze Symptoms",
        key="analyze_button"
    ):

        if not question.strip():

            st.error(
                "Please enter your symptoms."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing symptoms..."
                ):

                    response = requests.post(
                        f"{API_URL}/analyze",
                        json={
                            "question": question
                        },
                        timeout=180
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.success(
                        "Analysis completed."
                    )

                    # ---------------------------------
                    # Detected symptoms
                    # ---------------------------------

                    st.subheader(
                        "Detected Symptoms"
                    )

                    detected = result.get(
                        "detected_symptoms",
                        []
                    )

                    if detected:

                        cols = st.columns(
                            min(len(detected), 4)
                        )

                        for i, symptom in enumerate(
                            detected
                        ):

                            with cols[
                                i % len(cols)
                            ]:

                                st.success(
                                    f"✓ {symptom}"
                                )

                    else:

                        st.info(
                            "No supported symptoms were "
                            "detected from the entered text."
                        )

                    # ---------------------------------
                    # ML category and confidence
                    # ---------------------------------

                    col1, col2 = st.columns(2)

                    with col1:

                        st.subheader(
                            "ML Category"
                        )

                        category = result.get(
                            "possible_category"
                        )

                        if category:

                            st.info(
                                category
                            )

                        else:

                            st.info(
                                "No category available."
                            )

                    with col2:

                        st.subheader(
                            "Model Confidence"
                        )

                        confidence = result.get(
                            "model_confidence"
                        )

                        if confidence is not None:

                            confidence = float(
                                confidence
                            )

                            st.progress(
                                min(
                                    confidence,
                                    1.0
                                )
                            )

                            st.write(
                                f"{confidence * 100:.2f}%"
                            )

                        else:

                            st.write(
                                "Not available"
                            )

                    # ---------------------------------
                    # Confidence status
                    # ---------------------------------

                    st.subheader(
                        "Confidence Status"
                    )

                    st.write(
                        result.get(
                            "confidence_status",
                            "Not available"
                        )
                    )

                    # ---------------------------------
                    # Educational information
                    # ---------------------------------

                    st.subheader(
                        "Educational Information"
                    )

                    st.write(
                        result.get(
                            "answer",
                            "No answer returned."
                        )
                    )

                    # ---------------------------------
                    # Sources
                    # ---------------------------------

                    st.subheader(
                        "📚 Supporting Sources"
                    )

                    sources = result.get(
                        "sources",
                        []
                    )

                    if sources:

                        for i, source in enumerate(
                            sources,
                            start=1
                        ):

                            with st.expander(
                                f"Source {i}: "
                                f"{source.get('source', 'Unknown')} "
                                f"| Page "
                                f"{source.get('page', 'N/A')}"
                            ):

                                st.write(
                                    source.get(
                                        "text",
                                        ""
                                    )
                                )

                                st.write(
                                    f"Similarity: "
                                    f"{source.get('similarity', 0):.4f}"
                                )

                                st.write(
                                    f"Rerank score: "
                                    f"{source.get('rerank_score', 0):.4f}"
                                )

                    else:

                        st.info(
                            "No supporting sources returned."
                        )

                else:

                    st.error(
                        f"FastAPI error: "
                        f"{response.status_code}"
                    )

                    st.code(
                        response.text
                    )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI. "
                    "Make sure the FastAPI server is running."
                )

            except Exception as e:

                st.error(
                    f"Error: {str(e)}"
                )


# =========================================================
# TAB 2 — PDF Question Answering
# =========================================================

with tab2:

    st.header(
        "📄 Ask Questions About a Medical PDF"
    )

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success(
            f"Selected: {uploaded_file.name}"
        )

        if st.button(
            "Process PDF",
            key="process_pdf_button"
        ):

            try:

                with st.spinner(
                    "Processing PDF..."
                ):

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/process-pdf",
                        files=files,
                        timeout=300
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state[
                        "pdf_processed"
                    ] = True

                    st.session_state[
                        "pdf_filename"
                    ] = uploaded_file.name

                    st.success(
                        "PDF processed successfully."
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "File",
                            result.get(
                                "filename",
                                uploaded_file.name
                            )
                        )

                    with col2:

                        st.metric(
                            "Pages",
                            result.get(
                                "pages",
                                "N/A"
                            )
                        )

                    with col3:

                        st.metric(
                            "Chunks",
                            result.get(
                                "chunks",
                                "N/A"
                            )
                        )

                else:

                    st.error(
                        f"PDF processing failed: "
                        f"{response.status_code}"
                    )

                    st.code(
                        response.text
                    )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI."
                )

            except Exception as e:

                st.error(
                    f"Error: {str(e)}"
                )

    # -----------------------------------------------------
    # PDF question
    # -----------------------------------------------------

    if st.session_state.get(
        "pdf_processed",
        False
    ):

        st.divider()

        st.subheader(
            "Ask a Question"
        )

        st.info(
            f"Currently processed: "
            f"{st.session_state.pdf_filename}"
        )

        pdf_question = st.text_area(
            "Enter your question:",
            placeholder=(
                "Example: What are the symptoms "
                "described in this document?"
            ),
            height=120
        )

        top_k = st.slider(
            "Number of retrieved chunks",
            min_value=3,
            max_value=10,
            value=5
        )

        if st.button(
            "Ask Question",
            key="pdf_question_button"
        ):

            if not pdf_question.strip():

                st.error(
                    "Please enter a question."
                )

            else:

                try:

                    with st.spinner(
                        "Searching document and "
                        "generating answer..."
                    ):

                        response = requests.post(
                            f"{API_URL}/search-uploaded-pdf",
                            json={
                                "question": pdf_question,
                                "top_k": top_k
                            },
                            timeout=180
                        )

                    if response.status_code == 200:

                        result = response.json()

                        st.subheader(
                            "Answer"
                        )

                        st.write(
                            result.get(
                                "answer",
                                "No answer returned."
                            )
                        )

                        st.subheader(
                            "📚 Retrieved Sources"
                        )

                        sources = result.get(
                            "sources",
                            []
                        )

                        if sources:

                            for i, source in enumerate(
                                sources,
                                start=1
                            ):

                                with st.expander(
                                    f"Source {i} — "
                                    f"{source.get('source')} "
                                    f"| Page "
                                    f"{source.get('page')}"
                                ):

                                    st.write(
                                        source.get(
                                            "text",
                                            ""
                                        )
                                    )

                                    st.write(
                                        f"Similarity: "
                                        f"{source.get('similarity', 0):.4f}"
                                    )

                                    st.write(
                                        f"Rerank score: "
                                        f"{source.get('rerank_score', 0):.4f}"
                                    )

                        else:

                            st.info(
                                "No sources were returned."
                            )

                    else:

                        st.error(
                            f"Question answering failed: "
                            f"{response.status_code}"
                        )

                        st.code(
                            response.text
                        )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Cannot connect to FastAPI."
                    )

                except Exception as e:

                    st.error(
                        f"Error: {str(e)}"
                    )


# =========================================================
# TAB 3 — Medical Chat
# =========================================================

with tab3:

    st.header(
        "💬 Medical Information Chat"
    )

    st.write(
        "Ask follow-up questions and maintain "
        "context during the current chat session."
    )

    st.info(
        "Conversation history is maintained only "
        "for the current application session. "
        "It is not permanent medical record storage."
    )

    # -----------------------------------------------------
    # New chat
    # -----------------------------------------------------

    if st.button(
        "🆕 New Chat",
        key="new_chat_button"
    ):

        try:

            response = requests.post(
                f"{API_URL}/chat/new",
                timeout=30
            )

            if response.status_code == 200:

                result = response.json()

                st.session_state[
                    "chat_session_id"
                ] = result["session_id"]

                st.session_state[
                    "chat_messages"
                ] = []

                st.success(
                    "New conversation started."
                )

            else:

                st.error(
                    "Could not create a new chat."
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI."
            )

    # -----------------------------------------------------
    # Display messages
    # -----------------------------------------------------

    for message in st.session_state.chat_messages:

        with st.chat_message(
            message["role"]
        ):

            st.write(
                message["content"]
            )

    # -----------------------------------------------------
    # Chat input
    # -----------------------------------------------------

    user_question = st.chat_input(
        "Ask a medical information question..."
    )

    if user_question:

        # ---------------------------------------------
        # Create session automatically
        # ---------------------------------------------

        if not st.session_state.chat_session_id:

            try:

                response = requests.post(
                    f"{API_URL}/chat/new",
                    timeout=30
                )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state[
                        "chat_session_id"
                    ] = result["session_id"]

                else:

                    st.error(
                        "Could not create chat session."
                    )

                    st.stop()

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI."
                )

                st.stop()

        # ---------------------------------------------
        # Display user message
        # ---------------------------------------------

        st.session_state.chat_messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.write(
                user_question
            )

        # ---------------------------------------------
        # Send to backend
        # ---------------------------------------------

        try:

            with st.chat_message(
                "assistant"
            ):

                with st.spinner(
                    "Searching medical knowledge..."
                ):

                    response = requests.post(
                        f"{API_URL}/chat",
                        json={
                            "session_id":
                                st.session_state[
                                    "chat_session_id"
                                ],

                            "question":
                                user_question
                        },
                        timeout=180
                    )

                if response.status_code == 200:

                    result = response.json()

                    answer = result.get(
                        "answer",
                        "No answer returned."
                    )

                    st.write(
                        answer
                    )

                    # Save assistant response

                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                    # Sources

                    sources = result.get(
                        "sources",
                        []
                    )

                    if sources:

                        st.subheader(
                            "📚 Sources"
                        )

                        for source in sources:

                            st.write(
                                f"📄 "
                                f"{source.get('source', 'Unknown')} "
                                f"| Page "
                                f"{source.get('page', 'N/A')}"
                            )

                            st.caption(
                                f"Similarity: "
                                f"{source.get('similarity', 0):.4f} "
                                f"| Rerank: "
                                f"{source.get('rerank_score', 0):.4f}"
                            )

                else:

                    st.error(
                        f"Chat error: "
                        f"{response.status_code}"
                    )

                    st.code(
                        response.text
                    )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Make sure the backend is running."
            )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )