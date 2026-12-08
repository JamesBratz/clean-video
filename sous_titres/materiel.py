"""Carte graphique : détection et réglages par profil (NVIDIA ou AMD).

Profil « nvidia » (validé sur RTX 3090 24 Go, 08/12/2026) : calcul fp16 avec accumulation fp16, compilation des
blocs (Triton), SageAttention, lecture GGUF en mémoire verrouillée, modèle Q8_0, morceaux jusqu'à 13 000 jetons,
encodeur NVENC.

Profil « amd » (Radeon sous Windows avec PyTorch ROCm d'AMD, ex. RX 6900 XT 16 Go ; À VALIDER au premier essai) :
  - pas de Triton sous Windows pour AMD : ni compilation, ni SageAttention ;
  - pas de noyau d'attention fusionné sur RDNA2 (RX 6000) : PyTorch matérialiserait la matrice d'attention entière
    (têtes x jetons x jetons), trop grande ; elle est donc calculée par blocs de requêtes (vace._sdpa_blocs) ;
  - accumulation fp16 laissée au réglage par défaut de ROCm ;
  - GGUF lu sans copie ni tampon (np.memmap) : peu de RAM (16 Go) ;
  - VAE en fp32 découpé en tuiles (bf16 mal pris en charge par RDNA2) ;
  - avec moins de 22 Go de VRAM : modèle Q4_K_M (11,6 Go) et morceaux plafonnés à 7 000 jetons ;
  - encodeur vidéo AMD AMF, sinon x264.

Choix du profil : variable d'environnement CV_PROFIL (nvidia | amd, posée par l'option --profil), sinon détection
(torch.version.hip). Plafond de jetons : CV_MAX_JETONS (option --max-jetons), sinon selon la VRAM.
"""
import os

_CACHE = {}


def est_amd():
    import torch
    return getattr(torch.version, "hip", None) is not None


def vram_go():
    """Mémoire totale de la carte, en Go (0 si aucune carte)."""
    if "vram" not in _CACHE:
        try:
            import torch
            _CACHE["vram"] = torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            _CACHE["vram"] = 0.0
    return _CACHE["vram"]


def profil():
    p = os.environ.get("CV_PROFIL", "").strip().lower()
    if p in ("nvidia", "amd"):
        return p
    return "amd" if est_amd() else "nvidia"


def grande_carte():
    """Au moins 22 Go : le modèle Q8_0 (18,7 Go) tient sur la carte avec ses calculs."""
    return vram_go() >= 22


def max_jetons():
    """Plafond de taille d'un morceau (images latentes x patchs de 16x16 px), voir bandes.py."""
    v = os.environ.get("CV_MAX_JETONS", "").strip()
    if v:
        return int(v)
    return 13000 if grande_carte() else 7000


def quantifications():
    """Ordre de préférence des fichiers GGUF de Wan 2.1 VACE (le premier présent est utilisé)."""
    if grande_carte():
        return ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S"]
    return ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q3_K_M", "Q3_K_S"]


def reglages_wan21():
    """Réglages du moteur Wan 2.1 selon le profil (les valeurs nvidia sont celles validées sur le banc)."""
    if profil() == "amd":
        return {"PROFIL": "amd", "DT": "fp16", "VAE_DT": "fp32", "TUILES": "toujours", "COMPILE": False,
                "RAPIDE": "memmap", "ACC16": False, "SAGE": False, "BLOCS": True}
    return {"PROFIL": "nvidia", "DT": "fp16", "VAE_DT": "bf16", "TUILES": "auto", "COMPILE": True,
            "RAPIDE": "tampon", "ACC16": True, "SAGE": True, "BLOCS": False}
