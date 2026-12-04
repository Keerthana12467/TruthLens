# LEGACY: early Streamlit placeholder. Not used by TruthLens; FastAPI (backend.py) is the application.
import streamlit as st

st.set_page_config(
    page_title="Voice Scam Analyzer",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Voice Scam Transcript Analyzer")

st.write(
    "Upload a voice recording to analyze "
    "potentially suspicious communication patterns."
)

audio = st.file_uploader(
    "Upload voice recording",
    type=["wav", "mp3", "m4a"]
)

if audio:
    st.audio(audio)

    if st.button("Analyze Recording"):
        st.info("Next, we will connect speech-to-text and ML analysis.")
