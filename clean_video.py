"""clean-video : supprime les sous-titres incrustés d'une vidéo, en local, sans ComfyUI.
Cartes : NVIDIA 24 Go (validé sur RTX 3090) ou AMD Radeon sous Windows avec PyTorch ROCm (profil AMD, ex. RX 6900 XT
16 Go, à valider au premier essai) ; le profil est détecté, ou forcé par --profil.

Moteur par défaut : Wan 2.1 VACE 14B (GGUF Q8_0 sur 24 Go, Q4_K_M sur 16 Go, LoRA CausVid, 6 étapes). Wan 2.1 VACE est sous Apache-2.0,
mais la LoRA CausVid est sous CC BY-NC 4.0 (usage non commercial).
Autre moteur : --modele 2.2 (Wan 2.2 VACE Fun A14B, deux experts Q8_0, un à la fois sur la carte).
Détection : OCR sur la carte + bulle blanche entière ; recollage uniquement dans le masque ; audio d'origine copié.

Exemples :
  python clean_video.py video.mp4                        -> video_sans-sous-titres.mp4
  python clean_video.py video.mp4 -o propre.mp4
  python clean_video.py video.mp4 --mask-only            -> video_masque.mp4 (masque en rouge) + .masques.npz
  python clean_video.py video.mp4 --use-mask video_masque.masques.npz
  python clean_video.py a.mp4 b.mp4 c.mp4                -> mode lot : modèle chargé une fois par groupe
  python clean_video.py dossier\\ -o dossier_propre\\      -> toutes les vidéos du dossier
  python clean_video.py dossier\\ --reprendre             -> passe les vidéos déjà faites
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description="Suppression locale des sous-titres incrustés (Wan 2.1 VACE 14B).")
    p.add_argument("entree", nargs="+", help="vidéo(s) ou dossier(s) à nettoyer (plusieurs = mode lot)")
    p.add_argument("-o", "--sortie", help="fichier de sortie pour une vidéo, dossier de sortie pour plusieurs "
                                          "(défaut : <entree>_sans-sous-titres.mp4 à côté de la source)")
    p.add_argument("--reprendre", action="store_true", help="passe les vidéos dont la sortie existe déjà")
    p.add_argument("--lot-go", type=float, default=6.0,
                   help="RAM max (Go) des morceaux préparés en attente des experts ; au-delà, le lot est traité "
                        "par groupes (défaut 6)")
    p.add_argument("--modele", choices=["2.1", "2.2"], default="2.1",
                   help="2.1 : Wan 2.1 VACE 14B Q8 + CausVid (défaut, meilleure qualité) ; 2.2 : Wan 2.2 VACE Fun "
                        "A14B Q8 (plus rapide, mais peut inventer des lettres fantômes sur les grandes zones)")
    p.add_argument("--lora", choices=["causvid", "lightx2v"], default=None,
                   help="LoRA de vitesse de Wan 2.1. causvid (défaut) : rendu « H », 6 étapes, licence CC BY-NC 4.0 "
                        "(non commercial) ; lightx2v : Apache-2.0, 4 étapes, ~25 %% plus rapide, scintille un peu plus "
                        "et peut inventer de petits détails")
    p.add_argument("--etapes", type=int, default=None, help="étapes (défaut : 6 en 2.1 avec CausVid, 4 avec lightx2v "
                                                             "et en 2.2)")
    p.add_argument("--style", choices=["auto", "bulle", "texte"], default="auto",
                   help="bulle : sous-titres sur fond blanc ; texte : texte clair à contour ; auto : les deux")
    p.add_argument("--dilate", type=int, default=4, help="marge autour des sous-titres en px (défaut 4)")
    p.add_argument("--zone", help="ne garder que les sous-titres dont le centre est dans cette bande verticale, en %% (ex. 55-95)")
    p.add_argument("--grain", type=float, default=0.0, help="grain réinjecté dans la zone effacée (0 = aucun)")
    p.add_argument("--marge", type=int, default=48, help="contexte autour des bulles donné au modèle, en px")
    p.add_argument("--recouv", type=int, default=8, help="images de recouvrement entre morceaux d'un même plan")
    p.add_argument("--mask-only", action="store_true", help="ne calcule que le masque (aperçu rouge + .masques.npz)")
    p.add_argument("--use-mask", help="réutilise un masque .masques.npz")
    p.add_argument("--no-sage", action="store_true", help="désactive SageAttention")
    p.add_argument("--profil", choices=["auto", "nvidia", "amd"], default="auto",
                   help="réglages de la carte : auto (détection), nvidia (24 Go, validé) ou amd (Radeon sous Windows "
                        "avec PyTorch ROCm : attention par blocs, sans compilation ni SageAttention)")
    p.add_argument("--max-jetons", type=int, default=None,
                   help="taille maximale d'un morceau (images latentes x patchs de 16x16 px) ; défaut : 13000 sur une "
                        "carte de 24 Go, 7000 en dessous. À baisser si la mémoire de la carte déborde")
    a = p.parse_args()
    if a.profil != "auto":
        os.environ["CV_PROFIL"] = a.profil
    from sous_titres.pipeline import executer
    quoi = a.entree[0] if len(a.entree) == 1 else f"{len(a.entree)} entrées"
    print(f"clean_video : {quoi} ({'masque seul' if a.mask_only else 'Wan ' + a.modele})", flush=True)
    rapports = executer(a, journal=lambda s: print(s, flush=True))
    if any("erreur" in r for r in rapports):
        sys.exit(1)


if __name__ == "__main__":
    main()
