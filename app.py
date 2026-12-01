import os
import tempfile
import streamlit as st
from pydub import AudioSegment
from faster_whisper import WhisperModel

st.set_page_config(page_title="Transcritor WhatsApp", page_icon="🎙️")

st.title("🎙️ Transcritor de Áudio WhatsApp")
st.write("Faça upload de um áudio (.ogg, .opus, .mp3, .m4a, .wav) para converter em texto em português.")

@st.cache_resource
def carregar_modelo():
    return WhisperModel("small", device="cpu", compute_type="int8")

with st.spinner("Carregando motor de transcrição..."):
    modelo = carregar_modelo()

arquivo_audio = st.file_uploader(
    "Selecione o arquivo de áudio", 
    type=["ogg", "opus", "mp3", "m4a", "wav"]
)

if arquivo_audio is not None:
    st.audio(arquivo_audio)
    
    if st.button("Transcrever Áudio", type="primary"):
        with st.spinner("Convertendo e transcrevendo áudio... aguarde."):
            extensao = os.path.splitext(arquivo_audio.name)[1].lower()
            
            # Salva os bytes brutos usando getvalue() para evitar buffer vazio
            with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as tmp_orig:
                tmp_orig.write(arquivo_audio.getvalue())
                caminho_original = tmp_orig.name

            caminho_wav = caminho_original + ".wav"

            try:
                # Converte o áudio (ogg/opus/m4a) para WAV 16kHz mono via FFmpeg
                audio = AudioSegment.from_file(caminho_original)
                audio = audio.set_frame_rate(16000).set_channels(1)
                audio.export(caminho_wav, format="wav")

                # Executa a transcrição no arquivo WAV limpo
                segments, _ = modelo.transcribe(
                    caminho_wav,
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
