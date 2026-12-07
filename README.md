# clean-video — suppression locale des sous-titres incrustés

Efface les sous-titres incrustés (bulles blanches type TikTok/Reels, ou texte clair à contour) d'une vidéo,
entièrement en local sur une carte NVIDIA de 24 Go (testé sur RTX 3090), sans ComfyUI ni service en ligne.

## Utilisation

```powershell
cd D:\AI-models\clean-video
.venv\Scripts\python.exe clean_video.py "C:\chemin\video.mp4"
```

Sortie : `video_sans-sous-titres.mp4` à côté de la vidéo (audio d'origine recopié sans réencodage),
plus `video_sans-sous-titres.masques.npz` (masque réutilisable) et `.rapport.json` (temps par étape, licence).

| Option | Effet |
|---|---|
| `-o sortie.mp4` | fichier de sortie |
| `--mask-only` | calcule seulement le masque : vidéo d'aperçu (zones en rouge) + `.masques.npz` |
| `--use-mask fichier.masques.npz` | réutilise un masque déjà vérifié |
| `--style bulle` / `texte` / `auto` | type de sous-titres (défaut : `auto`, les deux) |
| `--zone 55-95` | ne garde que les sous-titres dont le centre est dans cette bande verticale (en %) |
| `--dilate 4` | marge autour des sous-titres, en px |
| `--modele 2.1` | Wan 2.1 VACE 14B au lieu de 2.2 (s'il est installé) |
| `--grain 0.5` | réinjecte du grain dans la zone effacée (0 par défaut) |

## Fonctionnement

1. **Lecture en mémoire** (ffmpeg), **découpage en plans** (coupes franches et jump cuts).
2. **Masques** : détection de texte RapidOCR (PP-OCR) sur la carte, une image sur deux ; un texte sur fond
   blanc fait masquer toute la bulle, un gros texte clair à contour sa boîte ; le texte de la scène (étiquettes,
   bijoux) est ignoré ; union temporelle et dilatation.
3. **Effacement** : Wan 2.2 VACE Fun A14B (deux experts GGUF Q8_0, LoRA lightx2v 4 étapes, CFG 1),
   **un expert à la fois** : l'expert « structure » traite tous les morceaux, puis l'expert « texture ».
   Chaque expert tient entièrement sur la carte (pas d'aller-retour avec la RAM). Les morceaux sont des fenêtres
   de ≤ 81 images dans un plan, recadrées serré autour des bulles (les bulles éloignées sont traitées à part).
   SageAttention (8 bits) accélère l'attention.
4. **Recollage** uniquement dans le masque (bord adouci) : hors des sous-titres, l'image est celle d'origine.
5. **Encodage** H.264 NVENC + audio d'origine.

## Performances mesurées (RTX 3090, vidéo 720x1280, 33,5 s, sous-titres sur tout le long)

| Version | Temps total | Par 10 s de vidéo |
|---|---|---|
| Wan 2.1 VACE 14B sous ComfyUI (premier essai) | 46 min | ~14 min |
| Wan 2.1 dans cet outil | 20,6 min | ~6,1 min |
| Wan 2.2 Q8 dans cet outil | 12,0 min | ~3,6 min |
| **Wan 2.2 Q8 optimisé (version actuelle)** | **10,6 min** | **~3,2 min** |

Qualité (jugement à l'aveugle par un modèle vision local, /5) : Wan 2.1 4,67 à 4,89 ; Wan 2.2 4,78.
Aucun mot résiduel détecté par OCR.

## Licences

- Wan 2.2 VACE Fun A14B, Wan 2.1 VACE, LoRA lightx2v : **Apache-2.0** (usage commercial libre).
- RapidOCR / PP-OCR : Apache-2.0.

## Installation

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Environ 51 Go de poids (encodeur de texte 11 Go, deux experts 2 x 18,7 Go, VAE, LoRA). Le texte du prompt est
encodé une fois puis mis en cache (`weights\cache_prompt_*.pt`) : l'encodeur n'est rechargé que si le prompt change.
Mémoire : ~19 Go de RAM au maximum, 24 Go de VRAM.
