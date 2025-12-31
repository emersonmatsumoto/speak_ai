import sys
import torch
import soundfile as sf
import numpy as np
from kokoro import KPipeline
from rvc_python.infer import RVCInference
import os

# ==========================================
# 🎭 MAPA DE PERSONAGENS (EDITE AQUI)
# ==========================================
PERSONAGENS = {
    "bob": {
        "modelo_rvc": "bob_esponja.pth",
        "voz_base": "am_adam",  # <--- Troque para af_sky
        "tom_pitch": 12,        # <--- Como a voz já é feminina, use um pitch baixo (2 a 5)
        "fidelidade": 0.75,
        "velocidade": 1.1
    },
    "silvio": {
        "modelo_rvc": "silvio.pth",
        "voz_base": "am_adam", 
        "tom_pitch": 0,        # Silvio tem tom normal/médio
        "fidelidade": 0.8,
        "velocidade": 1.2      # Silvio fala um pouco mais rápido
    },
    "patrick": {
        "modelo_rvc": "patrick_estrela.pth",
        "voz_base": "am_adam",
        "tom_pitch": -5,       # Patrick é mais grosso/grave
        "fidelidade": 0.7,
        "velocidade": 0.9
    }
}

# SELECIONE QUEM VAI FALAR AQUI:
QUEM_FALA = "bob" 

TEXTO_PARA_FALAR = "Olá! Eu sou o Bob Esponja e estou testando esse novo sistema de vozes!"

def mostrar_ajuda():
    print("\nUso correto:")
    print("  uv run main.py <personagem> \"<texto>\"")
    print("\nExemplo:")
    print("  uv run main.py bob \"Oi Emerson, eu sou o Bob Esponja!\"")
    print("\nPersonagens disponíveis:", ", ".join(PERSONAGENS.keys()))

# ==========================================
# ⚙️ MOTOR DO SISTEMA
# ==========================================

def gerar_fala():
    if len(sys.argv) < 3:
        mostrar_ajuda()
        return

    quem = sys.argv[1].lower()
    texto = sys.argv[2]
    
    config = PERSONAGENS.get(quem)
    # config = PERSONAGENS.get(QUEM_FALA)
    
    if not config:
        print(f"❌ Personagem '{QUEM_FALA}' não encontrado no Mapa!")
        return

    if not os.path.exists(config["modelo_rvc"]):
        print(f"⚠️ Erro: Arquivo {config['modelo_rvc']} não encontrado!")
        return

    print(f"🎙️ Usando configuração de: {QUEM_FALA.upper()}")
    print(f"   Base: {config['voz_base']} | Pitch: {config['tom_pitch']}")

    # 1. Kokoro TTS
    pipeline = KPipeline(lang_code='p', device='cuda')
    generator = pipeline(texto, voice=config["voz_base"], speed=config["velocidade"])
    audio_base = np.concatenate([audio for _, _, audio in generator])
    sf.write("temp_base.wav", audio_base, 24000)

    # 2. RVC Conversion
    rvc = RVCInference(device="cuda")
    rvc.load_model(config["modelo_rvc"])
    rvc.set_params(
        f0_up_key=config["tom_pitch"],
        f0_method="rmvpe",
        index_rate=config["fidelidade"],
        protect=0.33
    )
    
    try:
        nome_arquivo = f"resultado_{QUEM_FALA}.wav"
        rvc.infer_file("temp_base.wav", nome_arquivo)
        print(f"✨ SUCESSO! Arquivo gerado: {nome_arquivo}")
    except Exception as e:
        print(f"❌ Erro: {e}")

if __name__ == "__main__":
    gerar_fala()