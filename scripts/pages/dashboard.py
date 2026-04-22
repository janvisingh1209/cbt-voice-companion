import streamlit as st
import os
import json
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="Therapist Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------------
# Premium Dashboard CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .dashboard-header {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        border: 1px solid rgba(99, 102, 241, 0.3);
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .dash-title { 
        font-size: 1.8rem; 
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .dash-subtitle { color: rgba(255,255,255,0.5); font-size: 0.9rem; margin: 0; }

    .stat-card {
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .stat-value { font-size: 2rem; font-weight: 700; color: #818cf8; }
    .stat-label { font-size: 0.8rem; color: rgba(255,255,255,0.5); margin-top: 0.3rem; }

    .session-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s;
    }
    .session-card:hover { border-color: rgba(99,102,241,0.4); }
    .session-time { font-size: 0.75rem; color: rgba(255,255,255,0.4); }
    .session-emotion { 
        display: inline-block;
        background: rgba(192,132,252,0.15);
        color: #c084fc;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 500;
    }
    .session-technique {
        display: inline-block;
        background: rgba(129,140,248,0.15);
        color: #818cf8;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-left: 0.4rem;
    }
    .mood-badge {
        float: right;
        font-size: 1.2rem;
    }
    .no-data {
        text-align: center;
        padding: 3rem;
        color: rgba(255,255,255,0.3);
        border: 1px dashed rgba(255,255,255,0.1);
        border-radius: 14px;
    }
    [data-testid="stMetric"] {
        background: rgba(99,102,241,0.08);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(99,102,241,0.2);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Session Data
# ---------------------------------------------------------
SESSION_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sessions.json")

def load_sessions():
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "r") as f:
            return json.load(f)
    return []

sessions = load_sessions()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown("""
<div class="dashboard-header">
    <div>
        <p class="dash-title">📊 Therapist Dashboard</p>
        <p class="dash-subtitle">Session analytics and user wellbeing tracker</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("[← Back to Chat](/)")

# ---------------------------------------------------------
# No Data State
# ---------------------------------------------------------
if not sessions:
    st.markdown("""
    <div class="no-data">
        <h3>📭 No Sessions Yet</h3>
        <p>Complete a conversation and rate your mood to see your data here!</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------
# Aggregate Data
# ---------------------------------------------------------
df = pd.DataFrame(sessions)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["date"] = df["timestamp"].dt.date
df["hour"] = df["timestamp"].dt.hour

total_sessions = len(df)
avg_mood = df["mood_rating"].dropna().mean()
top_emotion = df["emotion"].dropna().mode()[0].title() if not df["emotion"].dropna().empty else "N/A"
top_technique = df["cbt_technique"].dropna().mode()[0].title() if not df["cbt_technique"].dropna().empty else "N/A"

mood_emoji_map = {1: "😢", 2: "😕", 3: "😐", 4: "🙂", 5: "😊"}

# ---------------------------------------------------------
# Key Metrics Row
# ---------------------------------------------------------
st.markdown("### 📈 At a Glance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Sessions", f"{total_sessions}")
c2.metric("Avg Mood Rating", f"{avg_mood:.1f} / 5.0" if not pd.isna(avg_mood) else "N/A")
c3.metric("Most Common Emotion", top_emotion)
c4.metric("Most Used Technique", top_technique)

st.divider()

# ---------------------------------------------------------
# Mood Trend Chart
# ---------------------------------------------------------
st.markdown("### 📉 Mood Over Time")
mood_df = df[df["mood_rating"].notna()][["timestamp", "mood_rating"]].copy()
mood_df = mood_df.sort_values("timestamp").set_index("timestamp")

if not mood_df.empty:
    st.line_chart(mood_df["mood_rating"], use_container_width=True, color="#818cf8")
    st.caption("Mood scale: 1 (😢 Very Low) → 5 (😊 Very High)")
else:
    st.info("Rate your mood after a conversation to see your trend chart!")

st.divider()

# ---------------------------------------------------------
# Emotion Distribution
# ---------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("### 😔 Emotion Breakdown")
    emotion_counts = df["emotion"].dropna().value_counts()
    if not emotion_counts.empty:
        emotion_df = pd.DataFrame({"count": emotion_counts})
        st.bar_chart(emotion_df, use_container_width=True, color="#c084fc")
    else:
        st.info("No emotion data yet.")

with col_right:
    st.markdown("### 🧠 CBT Techniques Used")
    technique_counts = df["cbt_technique"].dropna().value_counts()
    if not technique_counts.empty:
        technique_df = pd.DataFrame({"count": technique_counts})
        st.bar_chart(technique_df, use_container_width=True, color="#34d399")
    else:
        st.info("No technique data yet.")

st.divider()

# ---------------------------------------------------------
# Session History List
# ---------------------------------------------------------
st.markdown("### 🗂️ Session History")

for _, session in df.sort_values("timestamp", ascending=False).iterrows():
    ts = session["timestamp"].strftime("%b %d, %Y at %I:%M %p")
    emotion = session.get("emotion", "Unknown") or "Unknown"
    technique = session.get("cbt_technique", "Unknown") or "Unknown"
    mood = session.get("mood_rating")
    mood_display = mood_emoji_map.get(int(mood), "—") if mood and not pd.isna(mood) else "—"
    messages = session.get("messages", [])
    msg_count = len([m for m in messages if m["role"] == "user"])

    with st.expander(f"📅 {ts} — {msg_count} message(s)"):
        col_a, col_b, col_c = st.columns(3)
        col_a.markdown(f"**Emotion:** {emotion.title()}")
        col_b.markdown(f"**Technique:** {technique.title()}")
        col_c.markdown(f"**Mood After:** {mood_display} ({int(mood) if mood and not pd.isna(mood) else '—'}/5)")
        
        st.markdown("---")
        for msg in messages:
            role_icon = "👤" if msg["role"] == "user" else "🤖"
            st.markdown(f"**{role_icon} {msg['role'].title()}:** {msg['content']}")
