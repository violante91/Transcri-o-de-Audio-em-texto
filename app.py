import os
import subprocess
import tempfile
import wave
import numpy as np
import streamlit as st
from faster_whisper import WhisperModel

st.set_page_config(page_title="Transcritor WhatsApp", page_icon="🎙️")

st.title("🎙️ Transcritor de Áudio WhatsApp")
st.write("Faça upload de um áudio (.ogg, .opus, .mp3, .m4a, .wav) para converter em texto em português.")

@st.cache_resource
def carregar_modelo():
    return WhisperModel("small", device="cpu", compute_type="int8")

with st.spinner("Carregando motor de transcrição..."):
    modelo = carregar_modelo()

def ler_wav_para_float32(caminho_wav):
    with wave.open(caminho_wav, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    audio_int16 = np.frombuffer(frames, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32768.0

arquivo_audio = st.file_uploader(
    "Selecione o arquivo de áudio", 
    type=["ogg", "opus", "mp3", "m4a", "wav"]
)

if arquivo_audio is not None:
    st.audio(arquivo_audio)
    
    if st.button("Transcrever Áudio", type="primary"):
        with st.spinner("Convertendo e transcrevendo áudio... aguarde."):
            extensao = os.path.splitext(arquivo_audio.name)[1].lower()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as tmp_orig:
                tmp_orig.write(arquivo_audio.getvalue())
                caminho_original = tmp_orig.name

            caminho_wav = caminho_original + ".wav"

            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", caminho_original, "-ar", "16000", "-ac", "1", "-f", "wav", caminho_wav],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True
                )

                # Passa o array float32 direto ao modelo, evitando o PyAV/av.open
                audio_data = ler_wav_para_float32(caminho_wav)
                segments, _ = modelo.transcribe(
                    audio_data,
                    language="pt",
                    beam_size=5,
                    vad_filter=True
                )
                texto_final = " ".join([seg.text.strip() for seg in segments])

                st.subheader("Resultado:")
                st.text_area("Texto transcrito", value=texto_final, height=200)
                
                st.download_button(
                    label="Baixar transcrição (.txt)",
                    data=texto_final,
                    file_name="transcricao.txt",
                    mime="text/plain"
                )
            finally:
                for caminho in (caminho_original, caminho_wav):
                    if os.path.exists(caminho):
                        os.remove(caminho)
