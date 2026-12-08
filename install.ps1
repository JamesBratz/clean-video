# Installation de clean-video (Windows 11, ffmpeg dans le PATH, Python 3.12).
# Usage : powershell -ExecutionPolicy Bypass -File install.ps1 [-Amd [-Gfx gfx1030]] [-Quant Q4_K_M] [-Skill]
#                                                              [-AvecLightx2v] [-Avec22]
#   sans option : carte NVIDIA 24 Go (CUDA 12.8), Wan 2.1 VACE 14B en Q8_0 + LoRA CausVid (~31 Go de poids)
#   -Amd : carte AMD Radeon (PyTorch ROCm d'AMD, index stable repo.amd.com), Wan 2.1 VACE 14B en Q4_K_M (~24 Go de
#          poids, pour une carte de 16 Go). -Gfx : architecture de la carte (gfx1030 = RX 6800/6900 XT, gfx1100 =
#          RX 7900 XT/XTX, gfx1201 = RX 9070...). Profil AMD : à valider au premier essai (voir README).
#   -Quant : quantification GGUF de Wan 2.1 VACE (Q8_0, Q6_K, Q5_K_M, Q4_K_M...) ; défaut Q8_0, ou Q4_K_M avec -Amd
#   -Skill : installe aussi le skill Claude Code effacer-sous-titres (dans %USERPROFILE%\.claude\skills)
#   -AvecLightx2v : LoRA Apache-2.0 de Wan 2.1 (0,6 Go) pour --lora lightx2v
#   -Avec22 : Wan 2.2 VACE Fun A14B (deux experts Q8_0, ~38 Go) pour --modele 2.2 (cartes NVIDIA 24 Go seulement)
# La LoRA CausVid (moteur par défaut) est sous licence CC BY-NC 4.0 : usage non commercial.
param([switch]$Amd, [string]$Gfx = "gfx1030", [string]$Quant = "", [switch]$Skill, [switch]$AvecLightx2v,
      [switch]$Avec22)
$ErrorActionPreference = "Stop"
$ici = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ici
$py = Join-Path $ici ".venv\Scripts\python.exe"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw "ffmpeg introuvable : winget install Gyan.FFmpeg" }
if (-not $Amd -and -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "pilote NVIDIA introuvable (carte AMD : relancer avec -Amd)"
}
if ($Amd -and $Avec22) { Write-Host "-Avec22 ignore : Wan 2.2 n'est prevu que pour les cartes NVIDIA 24 Go"; $Avec22 = $false }
$uv = [bool](Get-Command uv -ErrorAction SilentlyContinue)

# 1) environnement Python
if (-not (Test-Path .venv)) {
    if ($uv) { uv venv .venv --python 3.12 } else { python -m venv .venv }
}
function Installer([string[]]$arguments) {
    if ($uv) { uv pip install --python $py @arguments } else { & $py -m pip install @arguments }
    if ($LASTEXITCODE -ne 0) { throw "installation Python en echec : $arguments" }
}
if ($Amd) {
    # PyTorch ROCm d'AMD : l'index contient aussi les dependances de PyTorch (numpy, sympy, filelock...)
    Installer @("--index-url", "https://stable.repo.amd.com/rocm/whl-next/", "torch[device-$Gfx]", "torchvision[device-$Gfx]")
    $tv = (& $py -c "import torch; print(torch.__version__)").Trim()
    $contraintes = Join-Path $env:TEMP "clean-video-contraintes.txt"
    Set-Content -Path $contraintes -Value "torch==$tv" -Encoding ascii  # garde ce PyTorch ROCm
    Installer @("-r", "requirements-commun.txt", "-c", $contraintes)
    & $py -c "import torch; assert torch.version.hip, 'PyTorch ROCm absent : une version CUDA ou CPU a ete installee'; assert torch.cuda.is_available(), 'carte AMD non vue par PyTorch ROCm : mettre a jour le pilote Adrenalin'; p = torch.cuda.get_device_properties(0); print('GPU :', p.name, '|', round(p.total_memory / 1e9, 1), 'Go | ROCm', torch.version.hip)"
} else {
    Installer @("-r", "requirements.txt")
    & $py -c "import torch; assert torch.cuda.is_available(), 'CUDA indisponible'; print('GPU :', torch.cuda.get_device_name(0))"
}
if ($LASTEXITCODE -ne 0) { throw "la carte graphique n'est pas utilisable par PyTorch" }

# 2) poids (Hugging Face ; Wan 2.1 VACE : Apache-2.0, LoRA CausVid : CC BY-NC 4.0)
$q = if ($Quant) { $Quant } elseif ($Amd) { "Q4_K_M" } else { "Q8_0" }
$avec22 = if ($Avec22) { "1" } else { "0" }
$avecl = if ($AvecLightx2v) { "1" } else { "0" }
& $py -c @"
from huggingface_hub import snapshot_download, hf_hub_download
import os
w = os.path.join(r'$ici', 'weights')
# encodeur de texte UMT5 (11 Go, sert une fois : le texte encode est mis en cache), tokenizer, VAE et config
snapshot_download('Wan-AI/Wan2.1-VACE-14B-diffusers', local_dir=os.path.join(w, 'wan-vace-14b'),
    allow_patterns=['model_index.json', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'vae/*', 'transformer/config.json'])
# Wan 2.1 VACE 14B (moteur par defaut) : GGUF + LoRA CausVid v1.5
hf_hub_download('QuantStack/Wan2.1_14B_VACE-GGUF', 'Wan2.1_14B_VACE-$q.gguf', local_dir=w)
hf_hub_download('Kijai/WanVideo_comfy', 'Wan21_CausVid_14B_T2V_lora_rank32_v1_5_no_first_block.safetensors', local_dir=w)
if '$avecl' == '1':  # LoRA de vitesse Apache-2.0 pour Wan 2.1 (--lora lightx2v)
    hf_hub_download('lightx2v/Wan2.1-Distill-Loras', 'wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors', local_dir=w)
if '$avec22' == '1':  # Wan 2.2 VACE Fun A14B : deux experts GGUF Q8_0 + LoRA lightx2v 4 etapes
    w22 = os.path.join(w, 'wan22-vace-fun')
    for f in ['HighNoise/Wan2.2-VACE-Fun-A14B-high-noise-Q8_0.gguf', 'LowNoise/Wan2.2-VACE-Fun-A14B-low-noise-Q8_0.gguf']:
        hf_hub_download('QuantStack/Wan2.2-VACE-Fun-A14B-GGUF', f, local_dir=w22)
    for f in ['wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors',
              'wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors']:
        hf_hub_download('lightx2v/Wan2.2-Distill-Loras', f, local_dir=w22)
print('poids OK')
"@
if ($LASTEXITCODE -ne 0) { throw "telechargement des poids en echec" }

# 3) skill Claude Code (option -Skill) : chemin de l'outil inscrit dans le skill
if ($Skill) {
    $dest = Join-Path $env:USERPROFILE ".claude\skills\effacer-sous-titres"
    New-Item -ItemType Directory -Force $dest | Out-Null
    $cible = Join-Path $dest "SKILL.md"
    if (Test-Path $cible) { Copy-Item $cible "$cible.ancien" -Force; Write-Host "skill existant garde en SKILL.md.ancien" }
    $texte = [IO.File]::ReadAllText((Join-Path $ici "skill\SKILL.md"), [Text.Encoding]::UTF8).Replace("{{CLEAN_VIDEO}}", $ici)
    [IO.File]::WriteAllText($cible, $texte, (New-Object Text.UTF8Encoding($false)))
    Write-Host "skill installe : $cible"
}
Write-Host "Installation terminee. Exemple : .venv\Scripts\python.exe clean_video.py video.mp4"
if ($Amd) { Write-Host "Carte AMD : premier essai conseille sur un extrait de 10 s (voir README, section Carte AMD)." }
