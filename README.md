# AI/ML Concept Playground

A hands-on Streamlit app for learning core LLM concepts using Groq's free API.

## Lessons

1. **Prompting Basics** — system vs. user prompts
2. **Temperature & Sampling** — how randomness affects output
3. **Streaming** — token-by-token generation
4. **Few-Shot Prompting** — teaching by example vs. zero-shot
5. **Mini RAG** — retrieval-augmented generation with a simple word-vector demo

## Setup

1. Get a free API key at https://console.groq.com/keys
2. Set it as an environment variable:
   - Windows (PowerShell): `$env:GROQ_API_KEY = "your_key_here"`
   - Windows (cmd): `set GROQ_API_KEY=your_key_here`
   - bash: `export GROQ_API_KEY=your_key_here`
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`
