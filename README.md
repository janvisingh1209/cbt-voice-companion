# 🧠 CBT Voice Companion

> A production-grade, RAG-based voice therapy assistant powered by Cognitive Behavioral Therapy (CBT) techniques. Built with a 3-layer safety architecture, real-time voice transcription, and a professional therapist dashboard.

---

## 🎬 Demo

| Main Chat Interface | Therapist Dashboard |
|---|---|
| Voice + text input, emotion detection, CBT responses | Mood trends, session history, analytics |

---

## 🏗️ Architecture

```mermaid
graph TD
    A[User Voice / Text Input] --> B{Layer 1: Crisis Detector}
    B -- Crisis Detected --> C[🚨 Emergency Hotline Response]
    B -- Safe --> D[RAG Pipeline]
    
    D --> E[Emotion Detector\nHuggingFace Model]
    D --> F[Hybrid Retrieval\nChromaDB + BM25]
    
    E --> G[LLM Response Generator\nGroq llama-3.1-8b]
    F --> G
    
    G --> H{Layer 3: Response Validator}
    H -- Invalid --> I[Safe Fallback Response]
    H -- Valid --> J[CBT Response to User]
    
    J --> K[Session History\ndata/sessions.json]
    K --> L[📊 Therapist Dashboard]
```

### Component Overview

| Component | File | Description |
|---|---|---|
| **Frontend** | `scripts/app.py` | Streamlit UI with voice recorder, mood rating |
| **Dashboard** | `scripts/pages/dashboard.py` | Analytics, mood trends, session history |
| **Crisis Detector** | `scripts/crisis_detector.py` | Layer 1 safety — regex-based crisis interception |
| **RAG Pipeline** | `scripts/rag_pipeline.py` | Hybrid semantic + BM25 retrieval from CBT knowledge base |
| **Emotion Detector** | `scripts/emotion_detector.py` | HuggingFace transformer for emotion classification |
| **LLM Response** | `scripts/llm_response.py` | Groq API with 3-model fallback chain |
| **Validator** | `scripts/validator.py` | Layer 3 safety — blocks medical advice, enforces length |
| **Embeddings** | `scripts/vectorspace.py` | ChromaDB vector store builder |
| **Chunking** | `scripts/chunks.py` | PDF ingestion and semantic chunking |

---

## ✨ Features

- 🎤 **Real-time Voice Input** — Whisper `tiny.en` model for local speech-to-text
- 🧠 **Emotion Detection** — Automatically detects emotion (sadness, anxiety, anger, etc.)
- 📚 **Hybrid RAG Retrieval** — Combines ChromaDB semantic search + BM25 keyword search
- 🛡️ **3-Layer Safety Architecture:**
  - Layer 1: Crisis Detection (regex-based, instant response)
  - Layer 2: LLM Prompt Boundaries (strict CBT-only system prompt)
  - Layer 3: Response Validator (blocks medical advice, enforces word limits)
- 🤖 **LLM Fallback Chain** — 3 Groq models in sequence to guarantee responses
- 📊 **Therapist Dashboard** — Mood trends, session analytics, conversation history
- 💾 **Persistent Sessions** — All conversations saved to local JSON

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- A free [Groq API Key](https://console.groq.com/keys)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/cbt-voice-companion.git
cd cbt-voice-companion
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Build the knowledge base (one-time setup)
```bash
cd scripts
python chunks.py       # Chunk the PDF knowledge base
python vectorspace.py  # Build the ChromaDB vector store
```

### 5. Set your API key and run
```bash
# Windows PowerShell
$env:GROQ_API_KEY="your_groq_key_here"

# Mac/Linux
export GROQ_API_KEY="your_groq_key_here"

# Start the app
streamlit run scripts/app.py
```

Open your browser at **http://localhost:8501**

---

## 📂 Project Structure

```
THERAPIST/
├── data/
│   ├── Thought-Record-Worksheet.pdf   # CBT knowledge base
│   └── sessions.json                  # Auto-generated session history
├── embeddings/                        # ChromaDB persistent vector store
├── scripts/
│   ├── pages/
│   │   └── dashboard.py              # Therapist analytics dashboard
│   ├── app.py                        # Main Streamlit application
│   ├── rag_pipeline.py               # Hybrid RAG retrieval
│   ├── llm_response.py               # Groq LLM with fallback chain
│   ├── emotion_detector.py           # HuggingFace emotion classifier
│   ├── crisis_detector.py            # Layer 1 safety system
│   ├── validator.py                  # Layer 3 response validator
│   ├── vectorspace.py                # ChromaDB builder
│   ├── chunks.py                     # PDF chunking pipeline
│   ├── evaluate.py                   # RAGAS evaluation framework
│   └── test_pipeline.py              # Day 12 test suite (20 tests)
├── .streamlit/
│   └── config.toml                   # Dark mode configuration
└── requirements.txt
```

---

## 📊 RAGAS Evaluation

Evaluated using the [RAGAS framework](https://docs.ragas.io/) with Groq as the judge model.

| Metric | Score | Description |
|---|---|---|
| **Faithfulness** | Evaluating | How grounded is the response in the retrieved CBT context? |
| **Answer Relevancy** | Evaluating | How relevant is the response to the user's question? |

> ⚠️ Full RAGAS evaluation scores are pending due to Groq API rate limits on the evaluation run. Re-run `python scripts/evaluate.py` to generate the latest scores.

---

## 🧪 Running Tests

```bash
python scripts/test_pipeline.py
```

**Test Results (Day 12):**
```
Total : 20
PASSED: 20  (100%)
FAILED: 0
```

Test coverage includes:
- 5 crisis detection scenarios
- 10 diverse emotional inputs (work stress, anxiety, sadness, anger...)
- 5 edge cases (very short input, question format, positive input, very long input)

---

## 🔒 Safety Architecture

This app prioritizes user safety above all else:

1. **Input Layer (Crisis Detection):** Any message containing self-harm language is immediately intercepted. The AI is bypassed entirely, and emergency resources (988 Lifeline, Crisis Text Line) are displayed instantly.

2. **Generation Layer (Prompt Boundaries):** The LLM is instructed via system prompt to act *only* as a CBT assistant — never as a doctor, never to diagnose.

3. **Output Layer (Validator):** Every AI response is scanned for banned medical terminology and checked for inappropriate length before it is shown to the user.

---

## 🗺️ Roadmap

- [x] Days 1-3: Knowledge base + emotion detector
- [x] Day 4: RAG pipeline with hybrid search
- [x] Day 5: LLM integration + prompt engineering + validator
- [x] Day 6: Whisper voice integration
- [x] Day 7: RAGAS evaluation framework
- [x] Days 8-9: Production safety system (crisis detection)
- [x] Days 10-11: Professional dashboard + session history
- [x] Day 12: Testing (20/20 passed)
- [x] Day 13: GitHub + documentation
- [ ] Day 14: Render deployment

---

## 🚀 Render Deployment

### Prepare the app for Render
1. Push this repository to GitHub.
2. Create a new Render Web Service and connect the repository.
3. Set the following environment variable in Render:
   - GROQ_API_KEY
4. Render will use the included Procfile and runtime.txt automatically.

### Required files
- Procfile
- runtime.txt
- render.yaml

### Start command
```bash
streamlit run scripts/app.py --server.port=$PORT --server.address=0.0.0.0
```

## ⚠️ Disclaimer

This application is an **educational AI project** and is **not a replacement for professional mental health care**. If you are experiencing a mental health crisis, please contact:

- 📞 **988 Suicide & Crisis Lifeline** (US): Call or text **988**
- 💬 **Crisis Text Line**: Text HOME to **741741**
- 🌍 **International**: [findahelpline.com](https://findahelpline.com)

---

## 👩‍💻 Built With

- [Streamlit](https://streamlit.io/) — Frontend UI
- [Groq](https://groq.com/) — LLM inference (llama-3.1-8b-instant)
- [ChromaDB](https://www.trychroma.com/) — Vector database
- [HuggingFace Transformers](https://huggingface.co/) — Emotion detection + Whisper
- [LangChain](https://www.langchain.com/) — RAG pipeline orchestration
- [RAGAS](https://docs.ragas.io/) — RAG evaluation framework
