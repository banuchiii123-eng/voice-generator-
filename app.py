
import streamlit as st
from groq import Groq
from gtts import gTTS
import io
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Saad AI Voice Assistant",
    page_icon="🎙️",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #00D4FF;
}
.subtitle {
    text-align: center;
    color: #aaaaaa;
    font-size: 16px;
}
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 48px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🎙️ SAAD AI VOICE ASSISTANT</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Speak naturally. Get intelligent AI voice replies.</div>',
    unsafe_allow_html=True
)

st.write("---")

# ---------------- API CONFIGURATION ----------------
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Please add your GROQ_API_KEY in Streamlit Secrets.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are Saad AI, a friendly and intelligent voice assistant. "
                "Reply naturally and conversationally. "
                "Respond in the same language as the user's message. "
                "Keep answers clear and suitable for spoken conversation."
            )
        }
    ]

# ---------------- LANGUAGE SETTINGS ----------------
languages = {
    "English": "en",
    "Urdu": "ur",
    "Hindi": "hi",
    "Arabic": "ar",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Italian": "it",
    "Turkish": "tr",
    "Portuguese": "pt",
    "Bengali": "bn",
    "Chinese": "zh-CN",
    "Japanese": "ja"
}

st.subheader("⚙️ Voice Settings")

selected_language = st.selectbox(
    "AI Voice Output Language",
    list(languages.keys())
)

st.info(
    "Select the language in which you want the AI's spoken reply."
)

st.write("---")

# ---------------- MICROPHONE INPUT ----------------
st.subheader("🎤 Speak to Your AI")

audio_file = st.audio_input(
    "Click the microphone and record your voice"
)

if audio_file is not None:

    if st.button("🚀 Generate AI Voice Reply"):

        try:
            with st.spinner("🎧 Converting your voice into text..."):

                audio_bytes = audio_file.getvalue()

                transcription = client.audio.transcriptions.create(
                    file=(
                        audio_file.name,
                        audio_bytes
                    ),
                    model="whisper-large-v3",
                    response_format="text"
                )

                user_text = (
                    transcription.text
                    if hasattr(transcription, "text")
                    else str(transcription)
                ).strip()

            if not user_text:
                st.warning("No speech detected. Please try again.")
                st.stop()

            st.success("Voice successfully converted into text!")

            st.subheader("📝 Your Transcribed Text")
            st.write(user_text)

            # ---------------- AI RESPONSE ----------------
            with st.spinner("🤖 AI is thinking..."):

                st.session_state.messages.append({
                    "role": "user",
                    "content": user_text
                })

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=st.session_state.messages,
                    temperature=0.7,
                    max_tokens=1024
                )

                ai_reply = response.choices[0].message.content

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": ai_reply
                })

            st.success("AI response generated!")

            st.subheader("🤖 AI Text Response")
            st.write(ai_reply)

            # ---------------- TEXT TO VOICE ----------------
            with st.spinner("🔊 Generating AI voice..."):

                tts = gTTS(
                    text=ai_reply,
                    lang=languages[selected_language],
                    slow=False
                )

                audio_output = io.BytesIO()
                tts.write_to_fp(audio_output)
                audio_output.seek(0)

            st.success("Your AI voice is ready!")

            st.subheader("🔊 Listen to AI Response")

            st.audio(
                audio_output.getvalue(),
                format="audio/mp3"
            )

            st.download_button(
                label="⬇️ Download AI Voice",
                data=audio_output.getvalue(),
                file_name="saad_ai_response.mp3",
                mime="audio/mpeg"
            )

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")

# ---------------- CHAT HISTORY ----------------
st.write("---")
st.subheader("💬 Conversation History")

for message in st.session_state.messages[1:]:
    if message["role"] == "user":
        st.markdown("**👤 You:**")
        st.write(message["content"])
    else:
        st.markdown("**🤖 Saad AI:**")
        st.write(message["content"])

if st.button("🗑️ Clear Conversation"):
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are Saad AI, a friendly and intelligent voice assistant. "
                "Reply naturally in the same language as the user."
            )
        }
    ]
    st.rerun()

st.write("---")
st.caption("Powered by Groq AI | Whisper | GPT-OSS 20B | gTTS")
