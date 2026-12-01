import os
import tempfile
import streamlit as st
from faster_whisper import WhisperModel

st.set_page_config(page_title="Transcritor WhatsApp", page_icon="🎙️")

st.title("🎙️ Transcritor de Áudio WhatsApp")
st.write("Faça upload de um áudio (.ogg, .opus, .mp3, .m4a, .wav) para converter em texto em português.")

# Cacheia o modelo na memória para evitar recarregamento a cada interação
@st.cache_resource
def carregar_modelo():
    # 'small' oferece bom equilíbrio entre velocidade e precisão no servidor gratuito
    return WhisperModel("small", device="cpu", compute_type="int8")

with st.spinner("Carregando motor de transcrição..."):
    modelo = carregar_modelo()

arquivo_audio = st.file_uploader(
    "Selecione o arquivo de áudio", 
    type=["ogg", "opus", "mp3", "m4a", "wav"]
)

if arquivo_audio is not None:
    # Exibe o player de áudio na tela
    st.audio(arquivo_audio)
    
    if st.button("Transcrever Áudio", type="primary"):
        with st.spinner("Transcrevendo áudio... aguarde."):
            # Salva o upload em um arquivo temporário com a extensão original
            extensao = os.path.splitext(arquivo_audio.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as tmp_file:
                tmp_file.write(arquivo_audio.read())
                caminho_temporario = tmp_file.name

            try:
                # Executa a transcrição em português removendo silêncios longos
                segments, _ = modelo.transcribe(
                    caminho_temporario,
                    language="pt",
                    beam_size=5,
                    vad_filter=True
                )
                texto_final = " ".join([seg.text.strip() for seg in segments])

                st.subheader("Resultado:")
                st.text_area("Texto transcrito", value=texto_final, height=200)
                
                # Botão para baixar a transcrição em .txt
                st.download_button(
                    label="Baixar transcrição (.txt)",
                    data=texto_final,
                    file_name="transcricao.txt",
                    mime="text/plain"
                )
            finally:
                # Remove o arquivo temporário do servidor
                if os.path.exists(caminho_temporario):
                    os.remove(caminho_temporario)
