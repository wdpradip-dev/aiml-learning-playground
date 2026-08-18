"""
AI/ML Concept Playground — Groq
Hands-on lessons: Prompting Basics · Temperature & Sampling · Streaming ·
Few-Shot Prompting · Mini Embeddings/RAG
"""
import os
import time
import math
import re
from collections import Counter

import streamlit as st
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="AI/ML Concept Playground",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is not set. Add it to Streamlit secrets (Cloud) or your environment (local).")
    st.stop()


st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem;
    text-align: center; border: 1px solid #334155;
}
.hero h1 { font-size: 2.2rem; font-weight: 800; margin: 0; color: #e2e8f0; }
.hero p { color: #94a3b8; margin: 0.4rem 0 0; }
.lesson-note {
    background: #0f172a; border: 1px solid #334155; border-radius: 10px;
    padding: 1rem 1.2rem; font-size: 0.92rem; color: #cbd5e1;
}
</style>
<div class="hero">
  <h1>🧪 AI/ML Concept Playground</h1>
  <p>Learn core LLM concepts hands-on, powered by Groq's free API</p>
</div>
""", unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.warning(
        "No GROQ_API_KEY found in environment. Get a free key at "
        "https://console.groq.com/keys, then set it before running:\n\n"
        "`set GROQ_API_KEY=your_key_here` (Windows) or put it in a `.env` file "
        "and load it, or `export GROQ_API_KEY=your_key_here` (bash)."
    )
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

MODELS = {
    "GPT-OSS 120B": "openai/gpt-oss-120b",
    "GPT-OSS 20B (Fastest)": "openai/gpt-oss-20b",
    "Qwen3.6 27B": "qwen/qwen3.6-27b",
    "Groq Compound": "groq/compound",
}

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    model_label = st.selectbox("Model", list(MODELS.keys()))
    model_id = MODELS[model_label]
    st.caption("Groq's free tier is generous — great for learning without cost.")

lessons = st.tabs([
    "1️⃣ Prompting Basics",
    "2️⃣ Temperature & Sampling",
    "3️⃣ Streaming",
    "4️⃣ Few-Shot Prompting",
    "5️⃣ Mini RAG (Embeddings)",
])

# ── Lesson 1: Prompting Basics ──────────────────────────────────────────────
with lessons[0]:
    st.markdown("### 1️⃣ Prompting Basics")
    st.markdown(
        '<div class="lesson-note">A <b>system prompt</b> sets the assistant\'s role and rules. '
        'A <b>user prompt</b> is the actual request. Same question, different system prompt → '
        'very different answers. Try it below.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        system_prompt = st.text_area(
            "System prompt", height=120,
            value="You are a pirate. Answer everything in pirate speak.",
        )
    with col2:
        user_prompt = st.text_area(
            "User prompt", height=120,
            value="Explain what a variable is in programming.",
        )
    if st.button("▶️ Run", key="run_basics"):
        with st.spinner("Thinking…"):
            resp = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        st.markdown("**Response:**")
        st.write(resp.choices[0].message.content)

# ── Lesson 2: Temperature & Sampling ────────────────────────────────────────
with lessons[1]:
    st.markdown("### 2️⃣ Temperature & Sampling")
    st.markdown(
        '<div class="lesson-note"><b>Temperature</b> controls randomness. Low (0.0–0.3) → '
        'focused, deterministic, repeatable. High (0.8–1.5) → creative, varied, sometimes '
        'incoherent. Run the same prompt at different temperatures to see the spread.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    temp_prompt = st.text_input(
        "Prompt", value="Write a one-sentence tagline for a coffee shop.",
        key="temp_prompt",
    )
    temps = st.multiselect(
        "Temperatures to compare", [0.0, 0.3, 0.7, 1.0, 1.5],
        default=[0.0, 0.7, 1.5],
    )
    if st.button("▶️ Compare", key="run_temp"):
        for t in sorted(temps):
            with st.spinner(f"Generating at temperature {t}…"):
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": temp_prompt}],
                    temperature=t,
                )
            st.markdown(f"**Temperature {t}:**")
            st.write(resp.choices[0].message.content)
            st.markdown("---")

# ── Lesson 3: Streaming ─────────────────────────────────────────────────────
with lessons[2]:
    st.markdown("### 3️⃣ Streaming Responses")
    st.markdown(
        '<div class="lesson-note">LLMs generate text <b>token by token</b>. Streaming sends '
        'each token to the UI as soon as it\'s produced, instead of waiting for the full '
        'response — this is why ChatGPT-style apps feel responsive.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    stream_prompt = st.text_input(
        "Prompt", value="Explain how neural networks learn, in 4 sentences.",
        key="stream_prompt",
    )
    if st.button("▶️ Stream", key="run_stream"):
        placeholder = st.empty()
        full_text = ""
        token_count = 0
        start = time.time()
        stream = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": stream_prompt}],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_text += delta
            token_count += 1
            placeholder.markdown(full_text + "▌")
        placeholder.markdown(full_text)
        elapsed = time.time() - start
        st.caption(f"⏱ {elapsed:.2f}s · ~{token_count} chunks streamed")

# ── Lesson 4: Few-Shot Prompting ────────────────────────────────────────────
with lessons[3]:
    st.markdown("### 4️⃣ Few-Shot Prompting")
    st.markdown(
        '<div class="lesson-note">Giving the model a few <b>input → output examples</b> '
        'before your real question teaches it the pattern you want, without any fine-tuning. '
        'Compare zero-shot vs few-shot on the same task.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    examples = st.text_area(
        "Few-shot examples (one per line, format: input | output)",
        height=140,
        value=(
            "great product, fast shipping | Positive\n"
            "terrible, broke in a day | Negative\n"
            "it's okay, does the job | Neutral"
        ),
    )
    target_input = st.text_input(
        "New input to classify", value="works fine but the box was damaged"
    )
    colA, colB = st.columns(2)
    if st.button("▶️ Compare Zero-shot vs Few-shot", key="run_fewshot"):
        with colA:
            st.markdown("**Zero-shot** (no examples)")
            with st.spinner("…"):
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{
                        "role": "user",
                        "content": f"Classify the sentiment: {target_input}",
                    }],
                    temperature=0,
                )
            st.write(resp.choices[0].message.content)
        with colB:
            st.markdown("**Few-shot** (with examples)")
            shot_lines = [l.strip() for l in examples.splitlines() if "|" in l]
            shot_text = "\n".join(
                f"Input: {i.strip()}\nOutput: {o.strip()}"
                for i, o in (l.split("|", 1) for l in shot_lines)
            )
            with st.spinner("…"):
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{
                        "role": "user",
                        "content": (
                            f"{shot_text}\n\nInput: {target_input}\nOutput:"
                        ),
                    }],
                    temperature=0,
                )
            st.write(resp.choices[0].message.content)

# ── Lesson 5: Mini RAG (Embeddings) ─────────────────────────────────────────
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def bow_vector(text: str, vocab: list[str]) -> list[float]:
    counts = Counter(tokenize(text))
    return [counts.get(w, 0) for w in vocab]

def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

with lessons[4]:
    st.markdown("### 5️⃣ Mini RAG (Retrieval-Augmented Generation)")
    st.markdown(
        '<div class="lesson-note">RAG retrieves relevant text <b>before</b> asking the LLM, '
        'so the model answers using your data instead of guessing. Real systems use neural '
        'embeddings; this lesson uses a simple word-count vector so you can see the mechanics '
        'without a heavy embedding model.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    default_docs = (
        "The Eiffel Tower is located in Paris, France, and was completed in 1889.\n"
        "Python is a high-level programming language created by Guido van Rossum.\n"
        "The Great Wall of China stretches over 13,000 miles across northern China.\n"
        "Photosynthesis is the process plants use to convert sunlight into energy.\n"
        "The Pacific Ocean is the largest and deepest ocean on Earth."
    )
    docs_text = st.text_area("Knowledge base (one fact per line)", value=default_docs, height=140)
    question = st.text_input("Question", value="When was the Eiffel Tower completed?")

    if st.button("▶️ Retrieve & Answer", key="run_rag"):
        docs = [d.strip() for d in docs_text.splitlines() if d.strip()]
        vocab = sorted(set(tokenize(docs_text + " " + question)))
        q_vec = bow_vector(question, vocab)
        scored = [(d, cosine_sim(q_vec, bow_vector(d, vocab))) for d in docs]
        scored.sort(key=lambda x: x[1], reverse=True)

        st.markdown("**Retrieval scores (cosine similarity):**")
        for d, score in scored:
            st.write(f"`{score:.3f}` — {d}")

        top_docs = [d for d, _ in scored[:2]]
        context = "\n".join(top_docs)

        with st.spinner("Generating grounded answer…"):
            resp = client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer ONLY using the provided context. If the context "
                                   "doesn't contain the answer, say so.",
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {question}",
                    },
                ],
                temperature=0,
            )
        st.markdown("**Grounded answer (using top 2 retrieved facts):**")
        st.success(resp.choices[0].message.content)
