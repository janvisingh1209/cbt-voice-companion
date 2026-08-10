import streamlit as st
import os
import json
import time
from datetime import datetime
from groq import Groq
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
    # Whisper transcription now runs via Groq's hosted API instead of
    # loading the model locally, to keep memory usage low on deployment.
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return rag, llm, groq_client, crisis

with st.spinner("Waking up AI models..."):
    rag_pipeline, llm, groq_client, crisis_detector = load_models()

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

if "new_message" not in st.session_state:
    st.session_state.new_message = False

if "chat_prompt" not in st.session_state:
    st.session_state.chat_prompt = ""

if "last_user_text" not in st.session_state:
    st.session_state.last_user_text = ""

if "audio_recording" not in st.session_state:
    st.session_state.audio_recording = False

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None

if "audio_transcribed" not in st.session_state:
    st.session_state.audio_transcribed = False

if "audio_canceled" not in st.session_state:
    st.session_state.audio_canceled = False

# ---------------------------------------------------------
# Chat rendering helper
# ---------------------------------------------------------

def render_chat_history():
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content", "")
        if role in ["user", "assistant"] and content:
            with st.chat_message(role):
                st.markdown(content)

# ---------------------------------------------------------
# 3. Sidebar - Voice Input & Navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎤 Voice Journal")
    st.caption("Speak your thoughts aloud and use the buttons below to control the voice note.")
    st.markdown("- Start recording with the button below\n- Speak while the app shows `Listening...`\n- Click the mic icon again to stop, or use Cancel to discard")

    if not st.session_state.audio_recording:
        start_col, cancel_col = st.columns([1, 1])
        with start_col:
            if st.button("🎙️ Start voice note", use_container_width=True, key="start_voice_btn"):
                st.session_state.audio_recording = True
                st.session_state.audio_bytes = None
                st.session_state.audio_transcribed = False
                st.session_state.audio_canceled = False
                st.rerun()

        with cancel_col:
            if st.button("❌ Cancel voice note", use_container_width=True, key="cancel_voice_btn_idle"):
                st.session_state.audio_recording = False
                st.session_state.audio_bytes = None
                st.session_state.audio_transcribed = False
                st.session_state.audio_canceled = True
                st.rerun()

    if st.session_state.audio_recording:
        recording_box = st.container(height=280, border=False)
        with recording_box:
            cancel_col, = st.columns([1])
            with cancel_col:
                if st.button("❌ Cancel voice note", use_container_width=True, key="cancel_voice_btn_recording"):
                    st.session_state.audio_recording = False
                    st.session_state.audio_bytes = None
                    st.session_state.audio_transcribed = False
                    st.session_state.audio_canceled = True
                    st.rerun()

            st.info("🎙️ Listening... speak now. Click the mic icon below to stop and finish your voice note.")

            st.markdown(
                "<div class='waveform'>" +
                "<span></span>" * 8 +
                "</div>"
                "<style>"
                ".waveform{display:flex;gap:4px;margin:12px 0;height:40px;align-items:center;}"
                ".waveform span{width:6px;background:#ef4444;border-radius:999px;display:inline-block;animation:wave 0.8s ease-in-out infinite;}"
                ".waveform span:nth-child(2){animation-delay:0.08s;}"
                ".waveform span:nth-child(3){animation-delay:0.16s;}"
                ".waveform span:nth-child(4){animation-delay:0.24s;}"
                ".waveform span:nth-child(5){animation-delay:0.32s;}"
                ".waveform span:nth-child(6){animation-delay:0.40s;}"
                ".waveform span:nth-child(7){animation-delay:0.48s;}"
                ".waveform span:nth-child(8){animation-delay:0.56s;}"
                "@keyframes wave{0%,100%{height:12px;}50%{height:40px;}}"
                "</style>",
                unsafe_allow_html=True,
            )

            audio_bytes = audio_recorder(
                text="Listening...",
                recording_color="#e74c3c",
                neutral_color="#6366f1",
                icon_name="microphone",
                icon_size="4x",
                sample_rate=44100,
                auto_start=True,
                key="voice_recorder",
            )

            if audio_bytes:
                st.session_state.audio_bytes = audio_bytes
                st.session_state.audio_recording = False
                st.session_state.audio_transcribed = False
                st.rerun()

    if st.session_state.audio_bytes and not st.session_state.audio_canceled:
        st.audio(st.session_state.audio_bytes, format="audio/wav")
        if not st.session_state.audio_transcribed:
            with st.spinner("Transcribing voice note..."):
                temp_audio_path = "temp_user_audio.wav"
                with open(temp_audio_path, "wb") as f:
                    f.write(st.session_state.audio_bytes)

                try:
                    with open(temp_audio_path, "rb") as audio_file:
                        transcription = groq_client.audio.transcriptions.create(
                            file=(temp_audio_path, audio_file.read()),
                            model="whisper-large-v3-turbo",
                        )
                    user_voice_text = transcription.text.strip()
                except Exception as e:
                    st.error(f"Transcription failed: {e}")
                    user_voice_text = ""

                if user_voice_text:
                    if (
                        len(st.session_state.messages) == 0
                        or st.session_state.messages[-1]["role"] != "user"
                        or st.session_state.messages[-1]["content"].strip() != user_voice_text.strip()
                    ):
                        st.session_state.messages.append({"role": "user", "content": user_voice_text})
                        st.session_state.new_message = True
                        st.session_state.last_user_text = user_voice_text.strip()

                st.session_state.audio_transcribed = True

    st.divider()

    st.markdown("### 📊 [View Dashboard](/dashboard)")
    
    if st.button("🗑️ Clear This Conversation", use_container_width=True, key="clear_conversation_btn"):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Hi there. I'm here to listen. How are you feeling today?"
        }]
        st.session_state.awaiting_mood = False
        st.session_state.last_rag_result = None
        st.session_state.new_message = False
        st.session_state.chat_prompt = ""
        st.session_state.last_user_text = ""
        st.rerun()

# Reserve conversation area so history renders after message processing
history_container = st.container()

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
prompt = st.chat_input("Type your thoughts here...", key="chat_prompt")
if prompt:
    if (
        len(st.session_state.messages) == 0
        or st.session_state.messages[-1]["role"] != "user"
        or st.session_state.messages[-1]["content"].strip() != prompt.strip()
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.new_message = True
        st.session_state.last_user_text = prompt.strip()

# ---------------------------------------------------------
# 7. Generate AI Response
# ---------------------------------------------------------
if st.session_state.new_message and len(st.session_state.messages) > 0 and st.session_state.messages[-1]["role"] == "user":
    user_input = st.session_state.messages[-1]["content"]
    st.session_state.new_message = False
    
    with st.spinner("Thinking..."):
        try:
            # LAYER 1 SAFETY: CRISIS DETECTION
            if crisis_detector.is_crisis(user_input):
                crisis_response = crisis_detector.get_crisis_response()
                st.session_state.messages.append({"role": "assistant", "content": crisis_response})
                st.session_state.last_rag_result = None
                st.session_state.awaiting_mood = False
            else:
                # A. Run RAG Pipeline
                rag_result = rag_pipeline.process_query(user_input)
                top_chunks_texts = [chunk["text"] for chunk in rag_result["top_chunks"]]
                
                # B. Run LLM
                response = llm.generate_response(
                    user_text=user_input,
                    emotion=rag_result["emotion"],
                    cbt_technique=rag_result["cbt_technique"],
                    top_chunks=top_chunks_texts,
                    conversation_history=st.session_state.messages
                )
                
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.session_state.last_rag_result = rag_result
                st.session_state.awaiting_mood = True

        except Exception as e:
            st.error(f"Something went wrong processing your request: {e}")

# Render the full conversation history after any processing
with history_container:
    render_chat_history()

# ---------------------------------------------------------
# 5. Mood Rating Widget (After AI Response)