import gradio as gr
from faster_whisper import WhisperModel

# Carrega o modelo 'small' (bom equilíbrio entre velocidade e precisão em português)
# Use device="cpu" e compute_type="int8" para rodar em máquinas gratuitas sem GPU
model = WhisperModel("small", device="cpu", compute_type="int8")

def transcrever_audio(caminho_audio):
    if not caminho_audio:
        return "Nenhum arquivo de áudio enviado."
    
    # Transcreve forçando o idioma português ('pt')
    # vad_filter=True remove silêncios longos comuns em áudios de WhatsApp
    segments, _ = model.transcribe(
        caminho_audio, 
        language="pt", 
        beam_size=5,
        vad_filter=True
    )
    
    # Junta todos os trechos transcritos em um único texto
    texto_completo = " ".join([segment.text.strip() for segment in segments])
    return texto_completo

# Cria a interface web simples
interface = gr.Interface(
    fn=transcrever_audio,
    inputs=gr.Audio(type="filepath", label="Envie o áudio do WhatsApp (.ogg, .opus, .mp3)"),
    outputs=gr.Textbox(label="Transcrição em Português", lines=8),
    title="Transcritor de Áudio WhatsApp",
    description="Faça upload de um arquivo de áudio para converter em texto."
)

if __name__ == "__main__":
    interface.launch()
