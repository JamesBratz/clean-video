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
   Accélérations, toutes vérifiées sur le banc d'essai (voir plus bas) :
   - calcul des experts en fp16 avec accumulation fp16 (`torch.backends.cuda.matmul.allow_fp16_accumulation`) ;
   - compilation des blocs répétés du transformeur (`compile_repeated_blocks`, torch.compile dynamique) ;
     l'attention SageAttention (8 bits) reste hors du graphe compilé ;
   - lecture du fichier GGUF d'un seul bloc, sans recopie, dans de la mémoire verrouillée (copie DMA vers la carte) ;
   - l'expert « structure » est lu pendant la lecture de la vidéo et les masques, l'expert « texture » pendant
     le calcul du premier ;
   - VAE en bf16 ; import de diffusers en arrière-plan ; tokenizer et encodeur de texte chargés seulement si le
     prompt change.

   La toute première exécution (ou après un nettoyage de `%TEMP%`) compile les noyaux : ~20 s de plus, une fois
   (cache dans `%TEMP%\torchinductor_<utilisateur>`).
4. **Recollage** uniquement dans le masque (bord adouci) : hors des sous-titres, l'image est celle d'origine.
5. **Encodage** H.264 NVENC + audio d'origine.

## Performances mesurées (RTX 3090, vidéo 720x1280, 33,5 s, sous-titres sur tout le long)

| Version | Temps total | Par 10 s de vidéo |
|---|---|---|
| Wan 2.1 VACE 14B sous ComfyUI (premier essai) | 46 min | ~14 min |
| Wan 2.1 dans cet outil | 20,6 min | ~6,1 min |
| Wan 2.2 Q8 dans cet outil | 12,0 min | ~3,6 min |
| Wan 2.2 Q8 optimisé (avant la boucle de vitesse) | 10,6 min | ~3,2 min |
| **Wan 2.2 Q8 après la boucle de vitesse (version actuelle)** | **6,2 min** | **~1,85 min** |

Détail de la version actuelle (s) : lecture 5, plans 3, masques 34, chargement des experts 9 + 6,
expert « structure » 113, expert « texture » 106, décodage 39, recollage 5, encodage 3.

Qualité (jugement à l'aveugle par un modèle vision local, /5) : Wan 2.1 4,67 à 4,89 ; Wan 2.2 4,78.
Aucun mot résiduel détecté par OCR. Après la boucle de vitesse, le garde-fou qualité passe face à la version
d'avant : texture de la zone effacée 0,964 contre 0,964, scintillement p50/p90 0,998/1,932 contre 0,993/1,918,
PSNR dans la zone effacée 34,8 dB.

## Banc d'essai (vitesse et qualité)

`bench\mesurer.py <nom_essai>` lance l'outil sur `bench\extrait_10s.mp4`, relève les temps par étape, passe le
garde-fou qualité `bench\garde_qualite.py` et ajoute une ligne à `bench\resultats.tsv`. Le garde-fou compare la
sortie à `bench\reference.mp4` (rendu d'avant les optimisations). Il passe si le PSNR dans le masque est d'au moins
38 dB (rendu identique à l'œil), ou si toutes les mesures restent dans la tolérance : aucun mot de plus lu par OCR,
texture de la zone effacée à ±7 %, scintillement médian et p90 au plus 5 % et 7 % au-dessus de la référence.
`bench\comparer_complet.py` applique le même contrôle à une vidéo entière. Les vidéos du banc ne sont pas suivies
par git ; chaque essai de la boucle est un commit `experiment:` (annulé par `git revert` s'il est écarté).

Boucle du 07/12/2026 sur l'extrait de 10 s : 259,0 s → 140,5 s (−46 %), garde-fou réussi à chaque étape gardée.

| Essai | Temps | Décision |
|---|---|---|
| référence | 259,0 s | — |
| VAE en bf16 | 247,5 s | gardé |
| lecture GGUF sans recopie | 215,3 s | gardé |
| fp16 + accumulation fp16 | 211,0 s | gardé |
| compilation des blocs (cache chaud) | 159,5 s | gardé |
| préchargement des experts | 153,9 s | gardé |
| mémoire verrouillée | 144,8 s | gardé |
| imports en arrière-plan | 140,5 s | gardé |
| contrôle : même code, nouveau passage | 139,1 s | reproductible |

## Pistes de vitesse testées et écartées (RTX 3090)

| Piste | Résultat |
|---|---|
| INT8 W8A8 (`torch._int_mm`) | 62 à 67 TOPS contre 106 à 126 TFLOPS en fp16 avec accumulation fp16 : plus lent |
| Compilation du VAE | 355,7 s à froid, 237,9 s à chaud contre 144,8 s, et gêne la compilation du transformeur |
| Un seul passage VAE pour les deux encodages (lot de 2) | 211,3 s contre 144,8 s |
| OCR des masques une image sur trois | aucun gain (140,3 s contre 140,5 s) : on garde une image sur deux |
| SageAttention 2 (roues Windows non officielles), fastvae, poids INT8 communautaires | sources non vérifiables ou inadaptées : non installés |

## Licences

- Wan 2.2 VACE Fun A14B, Wan 2.1 VACE, LoRA lightx2v : **Apache-2.0** (usage commercial libre).
- RapidOCR / PP-OCR : Apache-2.0.

## Installation

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Environ 51 Go de poids (encodeur de texte 11 Go, deux experts 2 x 18,7 Go, VAE, LoRA). Le texte du prompt est
encodé une fois puis mis en cache (`weights\cache_prompt_*.pt`) : l'encodeur n'est rechargé que si le prompt change.
Mémoire : pic mesuré ~23 Go de RAM (le fichier d'un expert, 18,7 Go, est lu en mémoire verrouillée), 24 Go de VRAM.
Laisser Windows gérer le fichier d'échange : la mémoire engagée du processus monte jusqu'à ~45 Go.
