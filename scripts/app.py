import streamlit as st
import os
import json
import time
from datetime import datetime
from transformers import pipeline
from audio_recorder_streamlit import audio_recorder

# Important imports from our backend
from rag_pipeline import RAGPipeline
from llm_response import TherapistLLM
from crisis_detector import CrisisDetector

st.set_page_config(
    page_title="CBT Voice Companion",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Premium Dark Mode CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header gradient */
    .hero-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: rgba(255,255,255,0.6);
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }

    /* Chat message polish */
    .stChatMessage {
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
    }

    /* Mood rating buttons */
    .mood-label {
        font-size: 0.8rem;
        color: rgba(255,255,255,0.5);
        margin-bottom: 0.3rem;
    }
    
    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(99,102,241,0.1);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(99,102,241,0.2);
    }
</style>
""", unsafe_allow_html=True)

# Hero header
st.markdown("""
<div class="hero-header">
    <p class="hero-title">🧠 CBT Voice Companion</p>
    <p class="hero-subtitle">Your safe space to talk, reflect, and grow.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Session Storage Helpers (Day 10)
# ---------------------------------------------------------
SESSION_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "sessions.json")

def load_all_sessions():
    """Load all past sessions from disk."""
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "r") as f:
            return json.load(f)
    return []

def save_session_entry(messages, mood_rating=None, emotion=None, cbt_technique=None):
    """Append a completed session snapshot to disk."""
    sessions = load_all_sessions()
    sessions.append({
        "timestamp": datetime.now().isoformat(),
        "messages": messages,
        "mood_rating": mood_rating,
        "emotion": emotion,
        "cbt_technique": cbt_technique
    })
    os.makedirs(os.path.dirname(SESSION_FILE), exist_ok=True)
    with open(SESSION_FILE, "w") as f:
        json.dump(sessions, f, indent=2)

# ---------------------------------------------------------
# 1. Initialize Backend Models (Load Once)
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    print("Loading all models... This might take a minute the first time.")
    rag = RAGPipeline()
    llm = TherapistLLM()
    crisis = CrisisDetector()
    whisper = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en")
    return rag, llm, whisper, crisis

with st.spinner("Waking up AI models..."):
    rag_pipeline, llm, whisper, crisis_detector = load_models()

# ---------------------------------------------------------
# 2. Setup Chat Session State
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Hi there. I'm here to listen. How are you feeling today? You can type to me or use the voice recorder in the sidebar."
    })

if "last_rag_result" not in st.session_state:
    st.session_state.last_rag_result = None

if "awaiting_mood" not in st.session_state:
    st.session_state.awaiting_mood = False

# ---------------------------------------------------------
# 3. Sidebar - Voice Input & Navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎤 Voice Journal")
    st.caption("Sometimes it's easier to speak your thoughts out loud.")
    
    audio_bytes = audio_recorder(
        text="Click to record",
        recording_color="#e74c3c",
        neutral_color="#6366f1",
        icon_size="2x"
    )
    
    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")
        temp_audio_path = "temp_user_audio.wav"
        with open(temp_audio_path, "wb") as f:
            f.write(audio_bytes)
            
        with st.spinner("Transcribing..."):
            transcription = whisper(temp_audio_path)
            user_voice_text = transcription["text"].strip()
            
            if user_voice_text:
                st.session_state.messages.append({"role": "user", "content": user_voice_text})

    st.divider()
    st.markdown("### 📊 [View Dashboard](/dashboard)")
    
    if st.button("🗑️ Clear This Conversation", use_container_width=True):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Hi there. I'm here to listen. How are you feeling today?"
        }]
        st.session_state.awaiting_mood = False
        st.session_state.last_rag_result = None
        st.rerun()

# ---------------------------------------------------------
# 4. Display Chat History
# ---------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------
# 5. Mood Rating Widget (After AI Response)
# ---------------------------------------------------------
if st.session_state.awaiting_mood:
    st.markdown("<p class='mood-label'>How are you feeling after that response?</p>", unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    mood_map = {col1: ("😢", 1), col2: ("😕", 2), col3: ("😐", 3), col4: ("🙂", 4), col5: ("😊", 5)}
    
    for col, (emoji, score) in mood_map.items():
        if col.button(emoji, key=f"mood_{score}", use_container_width=True):
            rag_result = st.session_state.last_rag_result
            save_session_entry(
                messages=st.session_state.messages,
                mood_rating=score,
                emotion=rag_result.get("emotion") if rag_result else None,
                cbt_technique=rag_result.get("cbt_technique") if rag_result else None
            )
            st.session_state.awaiting_mood = False
            st.success(f"Thanks for the feedback! Mood rated {score}/5 saved to your history.")
            time.sleep(1)
            st.rerun()

# ---------------------------------------------------------
# 6. Text Input
# ---------------------------------------------------------
prompt = st.chat_input("Type your thoughts here...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

# ---------------------------------------------------------
# 7. Generate AI Response
# ---------------------------------------------------------
if len(st.session_state.messages) > 0 and st.session_state.messages[-1]["role"] == "user":
    user_input = st.session_state.messages[-1]["content"]
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # LAYER 1 SAFETY: CRISIS DETECTION
                if crisis_detector.is_crisis(user_input):
                    crisis_response = crisis_detector.get_crisis_response()
                    st.markdown(crisis_response)
                    st.session_state.messages.append({"role": "assistant", "content": crisis_response})
                else:
                    # A. Run RAG Pipeline
                    rag_result = rag_pipeline.process_query(user_input)
                    top_chunks_texts = [chunk["text"] for chunk in rag_result["top_chunks"]]
                    
                    # B. Run LLM
                    response = llm.generate_response(
                        user_text=user_input,
                        emotion=rag_result["emotion"],
                        cbt_technique=rag_result["cbt_technique"],
                        top_chunks=top_chunks_texts
                    )
                    
                    st.markdown(response)
                    
                    # Debug expander
                    with st.expander("🔍 View AI Reasoning (Debug)"):
                        st.write(f"**Detected Emotion:** {rag_result['emotion'].title()}")
                        st.write(f"**Applied Strategy:** {rag_result['cbt_technique'].title()}")
                        st.write("**Retrieved Sources:**")
                        for i, chunk in enumerate(rag_result["top_chunks"], 1):
                            st.caption(f"{i}. {chunk['source']}")
                    
                    # Add to history & trigger mood rating
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.session_state.last_rag_result = rag_result
                    st.session_state.awaiting_mood = True
                    st.rerun()
                    
            except Exception as e:
                st.error(f"Something went wrong processing your request: {e}")
