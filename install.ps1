# Installation de clean-video (Windows, GPU NVIDIA 24 Go, ffmpeg dans le PATH).
# Usage : powershell -ExecutionPolicy Bypass -File install.ps1 [-Avec21]
#   -Avec21 : ajoute aussi Wan 2.1 VACE 14B (Q8, ~18 Go) en moteur alternatif (--modele 2.1)
param([switch]$Avec21)
$ErrorActionPreference = "Stop"
$ici = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ici

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw "ffmpeg introuvable : winget install Gyan.FFmpeg" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "pilote NVIDIA introuvable" }

# 1) environnement Python
if (Get-Command uv -ErrorAction SilentlyContinue) {
    if (-not (Test-Path .venv)) { uv venv .venv --python 3.12 }
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
} else {
    if (-not (Test-Path .venv)) { python -m venv .venv }
    .venv\Scripts\python.exe -m pip install -r requirements.txt
}
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA indisponible'; print('GPU :', torch.cuda.get_device_name(0))"

# 2) poids (~51 Go ; licences Apache-2.0)
$avec21 = if ($Avec21) { "1" } else { "0" }
.venv\Scripts\python.exe -c @"
from huggingface_hub import snapshot_download, hf_hub_download
import os
w = os.path.join(r'$ici', 'weights')
# encodeur de texte UMT5, tokenizer, VAE et config (communs à Wan 2.1 et 2.2)
snapshot_download('Wan-AI/Wan2.1-VACE-14B-diffusers', local_dir=os.path.join(w, 'wan-vace-14b'),
    allow_patterns=['model_index.json', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'vae/*', 'transformer/config.json'])
# Wan 2.2 VACE Fun A14B : deux experts GGUF Q8_0 + LoRA lightx2v 4 étapes
w22 = os.path.join(w, 'wan22-vace-fun')
for f in ['HighNoise/Wan2.2-VACE-Fun-A14B-high-noise-Q8_0.gguf', 'LowNoise/Wan2.2-VACE-Fun-A14B-low-noise-Q8_0.gguf']:
    hf_hub_download('QuantStack/Wan2.2-VACE-Fun-A14B-GGUF', f, local_dir=w22)
for f in ['wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors',
          'wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors']:
    hf_hub_download('lightx2v/Wan2.2-Distill-Loras', f, local_dir=w22)
if '$avec21' == '1':
    hf_hub_download('QuantStack/Wan2.1_14B_VACE-GGUF', 'Wan2.1_14B_VACE-Q8_0.gguf', local_dir=w)
    hf_hub_download('Kijai/WanVideo_comfy', 'Wan21_CausVid_14B_T2V_lora_rank32_v1_5_no_first_block.safetensors', local_dir=w)
print('poids OK')
"@
Write-Host "Installation terminee. Exemple : .venv\Scripts\python.exe clean_video.py video.mp4"
