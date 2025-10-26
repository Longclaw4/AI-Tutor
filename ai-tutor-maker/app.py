import os
# Avoid importing TensorFlow via transformers and suppress tokenizer parallel warnings
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import tempfile
import json
from typing import List, Tuple, Dict, Any

import streamlit as st

from modules.pdf_loader import extract_text_from_pdf, extract_text_from_pptx
from modules.embed_store import build_faiss_index
from modules.qa_engine import answer_query, generate_quiz_questions, evaluate_quiz_answers, analyze_document_profile


st.set_page_config(page_title="AI Tutor Maker", page_icon="🎓")

st.title("AI Tutor Maker 🎓")
st.caption("Upload lecture notes and take a quiz to test your knowledge, then chat with your AI tutor.")


@st.cache_data(show_spinner=False)
def split_text_into_chunks(text: str, chunk_size: int = 2000, overlap: int = 300) -> List[str]:
    """Split text into chunks with optimized size for better performance."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == length:
            break
        start = max(end - overlap, 0)
    return chunks


with st.sidebar:
    st.header("1) Upload Notes")
    uploaded_file = st.file_uploader("Choose a PDF or PPTX", type=["pdf", "pptx"]) 
    create_btn = st.button("Create Tutor")


# Initialize session state
if "retrieval" not in st.session_state:
    st.session_state.retrieval = None  # will store (index, model, text_chunks)
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = None
if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}
if "quiz_completed" not in st.session_state:
    st.session_state.quiz_completed = False
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = None
if "tutor_created" not in st.session_state:
    st.session_state.tutor_created = False
if "doc_profile" not in st.session_state:
    st.session_state.doc_profile = None


if create_btn:
    if not uploaded_file:
        st.warning("Please upload a PDF or PPTX first.")
    else:
        # Reset quiz state
        st.session_state.quiz_questions = None
        st.session_state.quiz_answers = {}
        st.session_state.quiz_completed = False
        st.session_state.quiz_score = None
        st.session_state.tutor_created = False
        
        # Persist the uploaded file to disk under data/
        os.makedirs("data", exist_ok=True)
        suffix = ".pdf" if uploaded_file.name.lower().endswith(".pdf") else ".pptx"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir="data") as tmp:
            tmp.write(uploaded_file.getbuffer())
            file_path = tmp.name

        # Progress indicators
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Extract text
        status_text.text("📄 Extracting text from document...")
        progress_bar.progress(20)
        
        if suffix == ".pdf":
            text = extract_text_from_pdf(file_path)
        else:
            text = extract_text_from_pptx(file_path)
        
        # Step 2: Split into chunks
        status_text.text("✂️ Splitting text into chunks...")
        progress_bar.progress(40)
        chunks = split_text_into_chunks(text)
        
        if not chunks:
            st.error("No text could be extracted from the document.")
        else:
            # Step 3: Create embeddings
            status_text.text("🧠 Creating embeddings (this may take a moment for large documents)...")
            progress_bar.progress(60)
            
            index, model, text_chunks = build_faiss_index(chunks)
            
            # Step 4: Finalize
            status_text.text("✅ Finalizing tutor setup...")
            progress_bar.progress(100)
            
            st.session_state.retrieval = (index, model, text_chunks)
            st.session_state.tutor_created = True

            # Lightweight document analysis to guide future answers
            try:
                st.session_state.doc_profile = analyze_document_profile(text_chunks)
            except Exception:
                st.session_state.doc_profile = None
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
            
            st.success("✅ Tutor Created Successfully!")
            st.info(f"📊 Document processed: {len(chunks)} chunks created from {len(text)} characters")


# Start Quiz Button
if st.session_state.tutor_created and not st.session_state.quiz_questions and not st.session_state.quiz_completed:
    st.header("2) Start Quiz")
    st.write("Ready to test your knowledge? Click below to generate a 10-question quiz based on your uploaded notes.")
    
    if st.button("Start Quiz", type="primary"):
        if st.session_state.retrieval:
            index, model, text_chunks = st.session_state.retrieval
            with st.spinner("Generating quiz questions..."):
                try:
                    quiz_questions = generate_quiz_questions(text_chunks)
                    st.session_state.quiz_questions = quiz_questions
                    st.rerun()
                except Exception as e:
                    st.error(f"Error generating quiz: {e}")
                    st.info("Using fallback questions based on document content.")

# Quiz Section
if st.session_state.quiz_questions and not st.session_state.quiz_completed:
    st.header("2) Take the Quiz")
    st.write("Test your knowledge with these 10 multiple-choice questions based on your uploaded notes:")
    
    quiz_questions = st.session_state.quiz_questions
    
    for i, question in enumerate(quiz_questions):
        st.subheader(f"Question {i+1}: {question['question']}")
        
        options = question['options']
        selected = st.radio(
            "Choose your answer:",
            options,
            key=f"q_{i}",
            index=None
        )
        st.session_state.quiz_answers[i] = selected
    
    if st.button("Submit Quiz", type="primary"):
        if len(st.session_state.quiz_answers) == len(quiz_questions):
            with st.spinner("Evaluating your answers..."):
                try:
                    score_result = evaluate_quiz_answers(quiz_questions, st.session_state.quiz_answers)
                    st.session_state.quiz_score = score_result
                    st.session_state.quiz_completed = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Error evaluating quiz: {e}")
        else:
            st.warning("Please answer all questions before submitting.")

# Quiz Results Section
if st.session_state.quiz_completed and st.session_state.quiz_score:
    st.header("2) Quiz Results")
    
    score_result = st.session_state.quiz_score
    total_questions = len(score_result['questions'])
    correct_answers = score_result['correct_count']
    percentage = (correct_answers / total_questions) * 100
    
    # Display overall score
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Score", f"{correct_answers}/{total_questions}")
    with col2:
        st.metric("Percentage", f"{percentage:.1f}%")
    with col3:
        if percentage >= 80:
            st.metric("Grade", "Excellent! 🎉")
        elif percentage >= 60:
            st.metric("Grade", "Good! 👍")
        else:
            st.metric("Grade", "Keep Learning! 📚")
    
    # Display feedback report
    st.subheader("📊 Performance Report")
    st.write(score_result['feedback'])
    
    # Show individual question results
    st.subheader("📝 Question Review")
    for i, (question, result) in enumerate(zip(score_result['questions'], score_result['results'])):
        with st.expander(f"Question {i+1}: {question['question']}"):
            st.write(f"**Your Answer:** {result['user_answer']}")
            st.write(f"**Correct Answer:** {result['correct_answer']}")
            if result['is_correct']:
                st.success("✅ Correct!")
            else:
                st.error("❌ Incorrect")
            if result['explanation']:
                st.write(f"**Explanation:** {result['explanation']}")
    
    # Reattempt Quiz Button
    st.subheader("🔄 Try Again")
    st.write("Want to test your knowledge with different questions? Click below to generate a new quiz.")
    
    if st.button("Reattempt Quiz", type="secondary"):
        # Reset quiz state for new attempt
        st.session_state.quiz_questions = None
        st.session_state.quiz_answers = {}
        st.session_state.quiz_completed = False
        st.session_state.quiz_score = None
        st.rerun()

# Tutor Chat Section
if st.session_state.retrieval:
    if st.session_state.quiz_completed:
        st.header("3) Ask Your Tutor")
    else:
        st.header("2) Ask Your Tutor")
    
    st.write("Ask any questions about your uploaded notes:")
    
    user_query = st.text_input("Your question:")
    ask_btn = st.button("Ask", type="primary")
    
    if ask_btn:
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            index, model, text_chunks = st.session_state.retrieval
            with st.spinner("Thinking..."):
                try:
                    answer = answer_query(
                        user_query,
                        index,
                        model,
                        text_chunks,
                        max_tokens=800,
                        doc_profile=st.session_state.doc_profile,
                    )
                    st.markdown("**Answer:**")
                    st.write(answer)
                    
                    # Show status if using local fallback
                    if "Based on the document content" in answer or "I found the following content" in answer:
                        st.info("💡 Note: Using local content analysis (APIs unavailable). For better answers, check your API configuration.")
                        
                except Exception as e:
                    st.error(f"Error: {e}")
else:
    st.info("👆 Please upload a document and create your tutor first!")


