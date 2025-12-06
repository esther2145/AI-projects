import streamlit as st
from yt_dlp import YoutubeDL
from faster_whisper import WhisperModel
import os, shutil, time

st.set_page_config(page_title="TubeMind", page_icon="🎥", layout="centered")

st.title("🎥 TubeMind")
st.caption("Paste any YouTube link → I watch it for you")

# --- Config ---
model_size = "large-v3"  # turbo is also great and smaller
device = "cuda" if os.system("nvidia-smi") == 0 else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

@st.cache_resource
def load_model():
    return WhisperModel(model_size, device=device, compute_type=compute_type)

model = load_model()

url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
if st.button("🚀 Transcribe & Analyze"):
    with st.spinner("Downloading video..."):
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': 'audio',
            'quiet': True,
        }
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    
    with st.spinner("Transcribing with Whisper (super fast on your laptop)..."):
        segments, info = model.transcribe("audio.webm" if os.path.exists("audio.webm") else "audio.m4a",
                                          beam_size=5, language="en")
        
        transcript = ""
        for segment in segments:
            transcript += f"[{segment.start:.1f}s → {segment.end:.1f}s] {segment.text}\n"
        
        st.success(f"Done! Language: {info.language} | Duration: {info.duration}s")
        st.text_area("Full Transcript", transcript, height=400)
        
        with open("transcript.txt", "w") as f:
            f.write(transcript)
        
        st.download_button("Download Transcript", transcript, "transcript.txt")