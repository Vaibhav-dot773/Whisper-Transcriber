import streamlit as st
import whisper
import tempfile
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

st.set_page_config(page_title="🎙️ Whisper Transcriber", layout="centered")

st.title("🎧 Whisper-Based Speech-to-Text Transcriber")
st.markdown("Upload an audio or video file and get the transcribed text using OpenAI's Whisper model.")

# Upload audio or video file
uploaded_file = st.file_uploader("Choose an audio/video file", type=["mp3", "wav", "m4a", "mp4", "mov"])

if uploaded_file is not None:
    # Show audio player
    st.audio(uploaded_file, format='audio/wav')

    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    # Load Whisper model
    with st.spinner("Loading Whisper model..."):
        model = whisper.load_model("base")  # Options: tiny, base, small, medium, large

    # Transcribe
    with st.spinner("Transcribing... This might take a few seconds."):
        result = model.transcribe(temp_path)

    # Display transcription
    st.success("Transcription Complete ✅")
    st.subheader("📝 Transcribed Text:")
    st.text_area("Transcription", result["text"], height=300)

    # Offer download
    st.download_button("📥 Download Transcription", result["text"], file_name="transcription.txt")

    # Clean up
    os.remove(temp_path)
