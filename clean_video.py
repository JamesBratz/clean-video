"""clean-video : supprime les sous-titres incrustés d'une vidéo, en local (RTX 3090), sans ComfyUI.

Moteur : Wan 2.2 VACE Fun A14B (deux experts GGUF Q8_0, un expert à la fois sur la carte), licence Apache-2.0.
Détection : OCR sur la carte + bulle blanche entière ; recollage uniquement dans le masque ; audio d'origine copié.

Exemples :
  python clean_video.py video.mp4                        -> video_sans-sous-titres.mp4
  python clean_video.py video.mp4 -o propre.mp4
  python clean_video.py video.mp4 --mask-only            -> video_masque.mp4 (masque en rouge) + .masques.npz
  python clean_video.py video.mp4 --use-mask video_masque.masques.npz
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description="Suppression locale des sous-titres incrustés (Wan 2.2 VACE Fun).")
    p.add_argument("entree", help="vidéo à nettoyer")
    p.add_argument("-o", "--sortie", help="fichier de sortie (défaut : <entree>_sans-sous-titres.mp4)")
    p.add_argument("--modele", choices=["2.2", "2.1"], default="2.2",
                   help="2.2 : Wan 2.2 VACE Fun A14B Q8 (défaut) ; 2.1 : Wan 2.1 VACE 14B Q8 si installé")
    p.add_argument("--etapes", type=int, default=None, help="étapes (défaut : 4 en 2.2, 6 en 2.1)")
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
    a = p.parse_args()
    from sous_titres.pipeline import executer
    print(f"clean_video : {a.entree} ({'masque seul' if a.mask_only else 'Wan ' + a.modele})", flush=True)
    executer(a, journal=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
