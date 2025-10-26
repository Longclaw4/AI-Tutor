"""
QA Engine: retrieve top-k chunks from FAISS and answer with OpenAI completion.
"""

from typing import List, Tuple, Optional, Dict

import os
import json

# Avoid importing TensorFlow/Keras through transformers; use PyTorch-only path.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import requests


def get_openai_client() -> Optional[OpenAI]:
    """Return OpenAI client if OPENAI_API_KEY is set, else None."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def retrieve_top_k(
    query: str,
    index: faiss.Index,
    model: SentenceTransformer,
    text_chunks: List[str],
    top_k: int = 4,
) -> List[Tuple[int, float]]:
    """Encode query and retrieve top-k most similar chunk indices with scores.

    Returns a list of (chunk_index, score).
    """
    query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    query_embedding = query_embedding.astype(np.float32)
    scores, indices = index.search(query_embedding, top_k)
    # index.search returns arrays; flatten the first row
    top_results: List[Tuple[int, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        top_results.append((int(idx), float(score)))
    return top_results


def analyze_document_profile(text_chunks: List[str], max_keywords: int = 24) -> Dict[str, List[str]]:
    """Lightweight analysis of the whole document to extract frequent keywords and headings.

    - Aggregates frequent terms across all chunks
    - Extracts likely section titles (short lines in Title Case)
    """
    full_text = "\n\n".join(text_chunks)
    # Tokenize and count
    tokens = [t.strip(".,:;!?()[]{}\"'`).-\n\t").lower() for t in full_text.split()]
    stop = {
        "the","a","an","and","or","but","if","then","than","that","this","those","these",
        "of","in","on","at","to","for","from","by","with","as","is","are","was","were",
        "be","being","been","it","its","into","about","over","under","between","within",
        "how","what","why","when","where","which","who","whom","whose","can","could","should",
        "would","may","might","do","does","did","done","make","makes","made","you","your"
    }
    freq: Dict[str, int] = {}
    for tok in tokens:
        if len(tok) <= 2 or tok in stop or not tok.isalpha():
            continue
        freq[tok] = freq.get(tok, 0) + 1
    keywords = [w for w, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:max_keywords]]

    # Extract headings heuristically
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    headings: List[str] = []
    for ln in lines:
        if 4 <= len(ln) <= 80 and (ln.istitle() or ln.isupper()):
            headings.append(ln[:80])
            if len(headings) >= 20:
                break

    return {"keywords": keywords, "headings": headings}


def generate_answer_with_openai(retrieved_text: str, query: str, max_tokens: int = 700, doc_profile: Optional[Dict[str, List[str]]] = None) -> str:
    """Use OpenAI 1.x Completions API constrained to retrieved_text with OpenRouter fallback."""
    profile_hint = ""
    if doc_profile:
        key_terms = ", ".join(doc_profile.get("keywords", [])[:10])
        profile_hint = f"\nDocument key terms: {key_terms}"
    prompt = (
        "Answer based only on the following notes:\n" +
        retrieved_text +
        profile_hint +
        "\n\nQuestion: " + query +
        "\nAnswer:"
    )

    client = get_openai_client()
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    # Try OpenAI first if available
    if client is not None:
        try:
            response = client.completions.create(
                model="gpt-3.5-turbo-instruct",
                prompt=prompt,
                temperature=0.2,
                max_tokens=max_tokens,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
            )
            return response.choices[0].text.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}. Trying OpenRouter fallback.")

    # Fallback to OpenRouter
    if openrouter_key:
        try:
            return generate_answer_with_openrouter_openai_sdk(prompt, openrouter_key, max_tokens)
        except Exception as e:
            print(f"OpenRouter API error: {e}")
            # Use local fallback
            return generate_local_answer(retrieved_text, query, doc_profile=doc_profile)
    
    # Final fallback - use local answer generation
    return generate_local_answer(retrieved_text, query, doc_profile=doc_profile)


def _extract_query_keywords(query: str, context_text: str, max_keywords: int = 8) -> list[str]:
    """Lightweight keyword extraction from query + context.

    Heuristic: tokenize, drop stopwords/short tokens, score by frequency in context
    and presence in query, then return top-N unique keywords preserving importance.
    """
    stopwords = {
        "the","a","an","and","or","but","if","then","than","that","this","those","these",
        "of","in","on","at","to","for","from","by","with","as","is","are","was","were",
        "be","being","been","it","its","into","about","over","under","between","within",
        "how","what","why","when","where","which","who","whom","whose","can","could","should",
        "would","may","might","do","does","did","done","make","makes","made"
    }
    def tokenize(text: str) -> list[str]:
        return [t.strip(".,:;!?()[]{}\"'`).-\n\t").lower() for t in text.split()]

    query_tokens = [t for t in tokenize(query) if len(t) > 2 and t not in stopwords]
    context_tokens = [t for t in tokenize(context_text) if len(t) > 2 and t not in stopwords]

    # Frequency in context
    freq: dict[str, int] = {}
    for t in context_tokens:
        freq[t] = freq.get(t, 0) + 1

    # Boost tokens that appear in query
    scores: dict[str, float] = {}
    for t, c in freq.items():
        scores[t] = float(c)
        if t in query_tokens:
            scores[t] *= 2.5

    # Seed with query tokens to ensure inclusion
    for t in query_tokens:
        scores[t] = scores.get(t, 0.0) + 3.0

    # Sort and dedupe while keeping top candidates
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    keywords: list[str] = []
    seen: set[str] = set()
    for term, _ in ranked:
        if term in seen:
            continue
        seen.add(term)
        keywords.append(term)
        if len(keywords) >= max_keywords:
            break
    return keywords


def _detect_simplify_intent(query: str) -> bool:
    """Detect if the user asked for a simpler/beginner-style explanation."""
    q = query.lower()
    signals = [
        "simple","simpler","beginner","easy","explain like","explain in simple",
        "kid","child","layman","plain english","basic terms","no jargon","short and simple"
    ]
    return any(s in q for s in signals)


def generate_local_answer(retrieved_text: str, query: str, doc_profile: Optional[Dict[str, List[str]]] = None) -> str:
    """Generate a local answer based on retrieved text when APIs are unavailable."""
    # Extract key sentences that might be relevant to the query
    sentences = [s.strip() for s in retrieved_text.split('.') if len(s.strip()) > 15]
    
    # Simple keyword matching to find relevant sentences
    query_words = set(query.lower().split())
    relevant_sentences = []
    
    for sentence in sentences:
        sentence_words = set(sentence.lower().split())
        # Check for word overlap
        overlap = len(query_words.intersection(sentence_words))
        if overlap > 0:
            relevant_sentences.append((sentence, overlap))
    
    # Sort by relevance (most overlapping words first)
    relevant_sentences.sort(key=lambda x: x[1], reverse=True)
    
    if relevant_sentences:
        # Take the most relevant sentences (up to 8) and merge
        top_sentences = [sent[0] for sent in relevant_sentences[:8]]
        merged = " ".join(top_sentences).replace("  ", " ").replace("..", ".").strip()

        # Extract keywords from merged context
        keywords = _extract_query_keywords(query, merged, max_keywords=8)
        # Merge with document-level keywords to guide focus
        if doc_profile and doc_profile.get("keywords"):
            for k in doc_profile["keywords"][:6]:
                if k not in keywords:
                    keywords.append(k)
        simplify = _detect_simplify_intent(query)

        # Paragraph-style explanation (no step headings)
        simple_expl = merged
        if simplify:
            simple_expl = simple_expl.replace("however", "but").replace("therefore", "so").replace("thus", "so")
        lead = "In simple terms, " if simplify else ""
        key_phrase = (", ".join(keywords[:3]) + ": ") if keywords else ""
        paragraph = f"{lead}{key_phrase}{simple_expl}"
        if len(merged) > 300:
            paragraph += " " + (merged[:180] + ("..." if len(merged) > 180 else ""))
        return paragraph.strip()
    else:
        # If no direct matches, show content and explain what's available
        content_preview = retrieved_text[:1200] + "..." if len(retrieved_text) > 1200 else retrieved_text
        
        # Extract some key terms from the content to suggest
        words = content_preview.lower().split()
        word_freq = {}
        for word in words:
            if len(word) > 4 and word.isalpha() and word not in ['which', 'there', 'their', 'these', 'those', 'where', 'when', 'what', 'about', 'after', 'before', 'during', 'within', 'without']:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        top_terms = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
        suggested_topics = [term for term, freq in top_terms if freq > 1]
        
        keywords = _extract_query_keywords(query, content_preview, max_keywords=6)
        if doc_profile and doc_profile.get("keywords"):
            for k in doc_profile["keywords"][:4]:
                if k not in keywords:
                    keywords.append(k)
        simplify = _detect_simplify_intent(query)
        explanation = content_preview
        if simplify:
            explanation = explanation.replace("however", "but").replace("therefore", "so").replace("thus", "so")
        lead = "In simple terms, " if simplify else ""
        key_phrase = (", ".join(keywords[:3]) + ": ") if keywords else ""
        paragraph = f"{lead}{key_phrase}{explanation}"
        if suggested_topics:
            paragraph += " " + f"You could also explore: {', '.join(suggested_topics[:3])}."
        return paragraph.strip()


def generate_answer_with_openrouter_openai_sdk(prompt: str, api_key: str, max_tokens: int = 700) -> str:
    """Use OpenRouter via OpenAI 1.x SDK with chat completions.

    Default model: meta-llama/llama-3.1-8b-instruct:free
    """
    referer = os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501")
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": referer,
            "X-Title": "AI Tutor Maker",
        },
    )
    messages = [
        {"role": "system", "content": "You are a helpful tutor that answers strictly from provided notes."},
        {"role": "user", "content": prompt},
    ]
    candidate_models = [
        "mistralai/mistral-7b-instruct:free",
        "qwen/qwen-2.5-7b-instruct:free",
        "google/gemma-7b-it:free",
        "meta-llama/llama-3.1-8b-instruct:free",
    ]
    last_err: Exception | None = None
    for model in candidate_models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as err:  # try next free model; also try without ":free"
            last_err = err
            try:
                response = client.chat.completions.create(
                    model=model.replace(":free", ""),
                    messages=messages,
                    temperature=0.2,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content.strip()
            except Exception as err2:
                last_err = err2
                continue
    # If all candidates fail, raise the last error
    if last_err:
        raise last_err
    raise RuntimeError("No available OpenRouter free models responded.")


def answer_query(
    query: str,
    index: faiss.Index,
    model: SentenceTransformer,
    text_chunks: List[str],
    top_k: int = 8,  # Increased from 4 to 8 for more context
    max_tokens: int = 700,
    doc_profile: Optional[Dict[str, List[str]]] = None,
) -> str:
    """Retrieve relevant chunks and generate an answer based only on them."""
    results = retrieve_top_k(query, index, model, text_chunks, top_k=top_k)
    retrieved_texts = [text_chunks[i] for i, _ in results]
    retrieved_text = "\n---\n".join(retrieved_texts)
    return generate_answer_with_openai(retrieved_text, query, max_tokens=max_tokens, doc_profile=doc_profile)


def generate_quiz_questions(text_chunks: List[str]) -> List[dict]:
    """Generate quiz questions based on the uploaded document content."""
    # Combine all text chunks for context
    full_text = "\n\n".join(text_chunks)
    
    prompt = f"""
You are creating a quiz based on the following document content. Generate exactly 10 multiple-choice questions that test understanding of the SPECIFIC topics, concepts, and information contained in this document.

IMPORTANT: Base your questions ONLY on the content provided below. Do not create generic questions.

Format your response as a JSON array with this structure:
[
  {{
    "question": "Based on the document, what is [specific concept from the text]?",
    "type": "multiple_choice",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct_answer": "Option A",
    "explanation": "Brief explanation of why this is correct based on the document"
  }},
  {{
    "question": "According to the document, which of the following is true about [specific topic]?",
    "type": "multiple_choice", 
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct_answer": "Option B",
    "explanation": "Brief explanation of why this is correct based on the document"
  }}
]

Requirements:
- Generate exactly 10 questions
- All questions must be multiple choice with 4 options each
- Base questions on SPECIFIC content from the document below
- Focus on key concepts, definitions, facts, and relationships mentioned in the text
- Make distractors plausible but clearly wrong based on the document content
- Test understanding of the actual material, not general knowledge
- Use specific terms, names, and concepts from the document

Document Content:
{full_text[:6000]}  # Increased limit to capture more content
"""

    client = get_openai_client()
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    try:
        if client is not None:
            response = client.completions.create(
                model="gpt-3.5-turbo-instruct",
                prompt=prompt,
                temperature=0.3,
                max_tokens=1500,
            )
            result = response.choices[0].text.strip()
        elif openrouter_key:
            result = generate_answer_with_openrouter_openai_sdk(prompt, openrouter_key, max_tokens=1500)
        else:
            print("No LLM key configured for quiz generation. Using fallback questions.")
            return create_fallback_questions(text_chunks)
        
        # Parse JSON response
        try:
            questions = json.loads(result)
            if len(questions) >= 5:  # Ensure we have enough questions
                return questions
            else:
                print(f"AI generated only {len(questions)} questions. Using fallback.")
                return create_fallback_questions(text_chunks)
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}. Using fallback questions.")
            return create_fallback_questions(text_chunks)
            
    except Exception as e:
        print(f"Error generating quiz: {e}. Using fallback questions.")
        return create_fallback_questions(text_chunks)


def create_fallback_questions(text_chunks: List[str]) -> List[dict]:
    """Create content-aware fallback questions if AI generation fails."""
    full_text = "\n\n".join(text_chunks)
    
    # Extract key terms and concepts
    words = full_text.lower().split()
    word_freq = {}
    for word in words:
        if len(word) > 4 and word.isalpha() and word not in ['which', 'there', 'their', 'these', 'those', 'where', 'when', 'what', 'about', 'after', 'before', 'during', 'within', 'without']:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Get top meaningful terms
    top_terms = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:15]
    key_terms = [term for term, freq in top_terms if freq > 1]
    
    # Extract sentences for better context
    sentences = [s.strip() for s in full_text.split('.') if len(s.strip()) > 20]
    
    questions = []
    
    # Create questions based on actual content
    for i in range(min(10, len(key_terms))):
        term = key_terms[i] if i < len(key_terms) else "content"
        
        # Find a sentence containing this term
        relevant_sentence = ""
        for sentence in sentences:
            if term in sentence.lower():
                relevant_sentence = sentence[:100] + "..." if len(sentence) > 100 else sentence
                break
        
        if relevant_sentence:
            questions.append({
                "question": f"Based on the document, which statement is true about '{term.title()}'?",
                "type": "multiple_choice",
                "options": [
                    f"'{term.title()}' is mentioned in the context: {relevant_sentence}",
                    f"'{term.title()}' is not discussed in the document",
                    f"'{term.title()}' is only mentioned once",
                    f"'{term.title()}' is the main topic of the document"
                ],
                "correct_answer": f"'{term.title()}' is mentioned in the context: {relevant_sentence}",
                "explanation": f"The document discusses '{term}' in the context shown above."
            })
        else:
            questions.append({
                "question": f"Which of the following terms appears in this document?",
                "type": "multiple_choice",
                "options": [term.title(), "Technology", "Science", "History"],
                "correct_answer": term.title(),
                "explanation": f"'{term}' appears multiple times in the document content."
            })
    
    # Add questions about document structure
    if len(sentences) > 0:
        questions.append({
            "question": "Based on the document content, what can you infer about its structure?",
            "type": "multiple_choice",
            "options": [
                "It contains detailed explanations and examples",
                "It is a simple list of facts",
                "It is primarily visual content",
                "It contains only questions"
            ],
            "correct_answer": "It contains detailed explanations and examples",
            "explanation": "The document appears to contain detailed textual content with explanations."
        })
    
    # Ensure we have exactly 10 questions
    while len(questions) < 10:
        questions.append({
            "question": "What type of information does this document primarily contain?",
            "type": "multiple_choice",
            "options": ["Educational content", "Entertainment", "Advertising", "Personal diary"],
            "correct_answer": "Educational content",
            "explanation": "The document appears to contain educational or informational content."
        })
    
    return questions[:10]


def evaluate_quiz_answers(questions: List[dict], user_answers: dict) -> dict:
    """Evaluate user's quiz answers and provide feedback."""
    results = []
    correct_count = 0
    
    for i, question in enumerate(questions):
        user_answer = user_answers.get(i, "")
        correct_answer = question["correct_answer"]
        
        # All questions are now multiple choice
        is_correct = user_answer == correct_answer
        
        if is_correct:
            correct_count += 1
            
        results.append({
            "user_answer": user_answer,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "explanation": question.get("explanation", "")
        })
    
    # Generate overall feedback
    feedback = generate_feedback_report(questions, results, correct_count)
    
    return {
        "questions": questions,
        "results": results,
        "correct_count": correct_count,
        "feedback": feedback
    }


def evaluate_short_answer(user_answer: str, correct_answer: str, question: str) -> bool:
    """Use AI to evaluate if a short answer is correct."""
    if not user_answer.strip():
        return False
        
    prompt = f"""
Question: {question}
Correct Answer: {correct_answer}
User Answer: {user_answer}

Evaluate if the user's answer is correct. Consider:
- Key concepts mentioned
- Accuracy of information
- Completeness of response

Respond with only "CORRECT" or "INCORRECT" followed by a brief explanation.
"""

    client = get_openai_client()
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    try:
        if client is not None:
            response = client.completions.create(
                model="gpt-3.5-turbo-instruct",
                prompt=prompt,
                temperature=0.1,
                max_tokens=100,
            )
            result = response.choices[0].text.strip()
        elif openrouter_key:
            result = generate_answer_with_openrouter_openai_sdk(prompt, openrouter_key, max_tokens=100)
        else:
            # Fallback: simple keyword matching
            return simple_answer_evaluation(user_answer, correct_answer)
        
        return result.upper().startswith("CORRECT")
        
    except Exception:
        return simple_answer_evaluation(user_answer, correct_answer)


def simple_answer_evaluation(user_answer: str, correct_answer: str) -> bool:
    """Simple fallback evaluation using keyword matching."""
    user_words = set(user_answer.lower().split())
    correct_words = set(correct_answer.lower().split())
    
    # If user answer contains at least 30% of the correct answer keywords
    overlap = len(user_words.intersection(correct_words))
    return overlap >= len(correct_words) * 0.3


def generate_feedback_report(questions: List[dict], results: List[dict], correct_count: int) -> str:
    """Generate a comprehensive feedback report."""
    total_questions = len(questions)
    percentage = (correct_count / total_questions) * 100
    
    feedback = f"""
**Overall Performance: {correct_count}/{total_questions} ({percentage:.1f}%)**

**Strengths:**
"""
    
    if percentage >= 80:
        feedback += "🎉 Excellent work! You have a strong understanding of the material."
    elif percentage >= 60:
        feedback += "👍 Good job! You understand most concepts but could benefit from reviewing some areas."
    else:
        feedback += "📚 Keep studying! Focus on understanding the key concepts better."
    
    feedback += f"\n\n**Multiple Choice Questions:** {correct_count}/{total_questions} ({percentage:.1f}%)"
    
    feedback += "\n\n**Recommendations:**"
    if percentage < 60:
        feedback += "\n- Review the material thoroughly before retaking the quiz"
        feedback += "\n- Focus on understanding key concepts rather than memorizing"
        feedback += "\n- Ask your AI tutor specific questions about topics you missed"
    elif percentage < 80:
        feedback += "\n- Review the questions you got wrong"
        feedback += "\n- Practice explaining concepts in your own words"
        feedback += "\n- Use the AI tutor to clarify any remaining doubts"
    else:
        feedback += "\n- Great job! Consider exploring advanced topics with your AI tutor"
        feedback += "\n- Try asking more challenging questions to deepen your understanding"
    
    return feedback


def summarize_topics_map_reduce(text_chunks: List[str], max_tokens: int = 700) -> str:
    """Create an outline of topics across all chunks using a map-reduce pattern.

    Map step: summarize each chunk into bullet points.
    Reduce step: merge bullet summaries into a final outline.
    """
    client = get_openai_client()
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    def summarize_chunk(chunk: str) -> str:
        prompt = (
            "Summarize the following lecture notes chunk into 3-6 concise bullet points of distinct topics.\n" +
            chunk
        )
        if client is not None:
            try:
                resp = client.completions.create(
                    model="gpt-3.5-turbo-instruct",
                    prompt=prompt,
                    temperature=0.2,
                    max_tokens=min(512, max_tokens // 2),
                )
                return resp.choices[0].text.strip()
            except Exception:
                pass
        if openrouter_key:
            return generate_answer_with_openrouter_openai_sdk(prompt, openrouter_key, max_tokens=min(512, max_tokens // 2))
        raise RuntimeError("No LLM key configured for summarization.")

    partial_summaries: List[str] = []
    # Process in batches to limit token usage
    for chunk in text_chunks:
        partial_summaries.append(summarize_chunk(chunk))

    merged_prompt = (
        "Merge and deduplicate the following bullet lists into a single hierarchical outline. "
        "Group related items under clear section headings and sub-points. Keep it concise.\n\n" +
        "\n\n".join(partial_summaries)
    )

    if client is not None:
        try:
            final_resp = client.completions.create(
                model="gpt-3.5-turbo-instruct",
                prompt=merged_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            return final_resp.choices[0].text.strip()
        except Exception:
            pass
    if openrouter_key:
        return generate_answer_with_openrouter_openai_sdk(merged_prompt, openrouter_key, max_tokens=max_tokens)
    raise RuntimeError("No LLM key configured for summarization.")


