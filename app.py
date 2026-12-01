import os
import subprocess
import tempfile
import wave
import numpy as np
import streamlit as st
from faster_whisper import WhisperModel

st.set_page_config(
    page_title="Transcritor WhatsApp Pro",
    page_icon="🎙️",
    layout="centered",
)

st.title("🎙️ Transcritor de Áudio WhatsApp")
st.write("Envie um ou mais áudios (.ogg, .opus, .mp3, .m4a, .wav) para converter em texto em português.")

# Seletor de modelo para ajustar velocidade vs. precisão na RAM gratuita
tamanho_modelo = st.selectbox(
    "Qualidade / Velocidade do modelo",
    options=["base", "small"],
    index=1,
    help="'base' é mais rápido e usa menos memória; 'small' tem maior precisão."
)

@st.cache_resource
def carregar_modelo(nome_modelo: str):
    return WhisperModel(nome_modelo, device="cpu", compute_type="int8")

with st.spinner(f"Carregando modelo '{tamanho_modelo}'..."):
    modelo = carregar_modelo(tamanho_modelo)

def ler_wav_para_float32(caminho_wav: str) -> np.ndarray:
    with wave.open(caminho_wav, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    audio_int16 = np.frombuffer(frames, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32768.0

def transcrever_arquivo(arquivo_uploaded, modelo_whisper) -> str:
    extensao = os.path.splitext(arquivo_uploaded.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as tmp_orig:
        tmp_orig.write(arquivo_uploaded.getvalue())
        caminho_original = tmp_orig.name

    caminho_wav = caminho_original + ".wav"

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", caminho_original, "-ar", "16000", "-ac", "1", "-f", "wav", caminho_wav],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        audio_data = ler_wav_para_float32(caminho_wav)
        segments, _ = modelo_whisper.transcribe(
            audio_data,
            language="pt",
            beam_size=5,
            vad_filter=True,
        )
        return " ".join([seg.text.strip() for seg in segments if seg.text.strip()])
    finally:
        for caminho in (caminho_original, caminho_wav):
            if os.path.exists(caminho):
                os.remove(caminho)

arquivos_audio = st.file_uploader(
    "Selecione os arquivos de áudio",
    type=["ogg", "opus", "mp3", "m4a", "wav"],
    accept_multiple_files=True,
)

if arquivos_audio:
    st.markdown("### Áudios selecionados")
    for arq in arquivos_audio:
        st.caption(f"📎 {arq.name}")
        st.audio(arq)

    if st.button("Transcrever Tudo", type="primary"):
        resultados = []
        progresso = st.progress(0)
        status_texto = st.empty()

        total = len(arquivos_audio)
        for idx, arq in enumerate(arquivos_audio):
            status_texto.info(f"Transcrevendo ({idx + 1}/{total}): {arq.name}...")
            texto = transcrever_arquivo(arq, modelo)
            resultados.append((arq.name, texto))
            progresso.progress((idx + 1) / total)

        status_texto.success("Transcrição concluída!")

        # Monta texto consolidado para copiar ou baixar de uma vez
        texto_consolidado = "\n\n".join(
            [f"[{nome}]\n{txt}" for nome, txt in resultados]
        )

        st.markdown("### Resultado Consolidado")
        st.text_area("Copie ou edite o texto aqui", value=texto_consolidado, height=260)

        st.download_button(
            label="Baixar todas as transcrições (.txt)",
            data=texto_consolidado,
            file_name="transcricoes_whatsapp.txt",
            mime="text/plain",
        )
