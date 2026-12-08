# clean-video — suppression locale des sous-titres incrustés

Efface les sous-titres incrustés (bulles blanches type TikTok/Reels, ou texte clair à contour) d'une vidéo,
entièrement en local, sans ComfyUI ni service en ligne. Cartes : NVIDIA 24 Go (validé sur RTX 3090) ou AMD Radeon
sous Windows 11 (profil AMD, prévu pour une RX 6900 XT 16 Go, à valider au premier essai : voir « Carte AMD »).

## Utilisation

```powershell
cd D:\AI-models\clean-video
.venv\Scripts\python.exe clean_video.py "C:\chemin\video.mp4"
```

Sortie : `video_sans-sous-titres.mp4` à côté de la vidéo (audio d'origine recopié sans réencodage),
plus `video_sans-sous-titres.masques.npz` (masque réutilisable) et `.rapport.json` (temps par étape, licence).

Plusieurs vidéos (mode lot) : les donner en une seule commande, ou donner un dossier.

```powershell
.venv\Scripts\python.exe clean_video.py "C:\chemin\dossier"                 # toutes les vidéos du dossier
.venv\Scripts\python.exe clean_video.py a.mp4 b.mp4 c.mp4 -o "C:\propres"   # sorties dans un autre dossier
.venv\Scripts\python.exe clean_video.py "C:\chemin\dossier" --reprendre     # reprise : passe celles déjà faites
```

| Option | Effet |
|---|---|
| `-o sortie.mp4` / `-o dossier` | fichier de sortie (une vidéo) ou dossier de sortie (plusieurs vidéos) |
| `--reprendre` | passe les vidéos dont la sortie existe déjà |
| `--lot-go 6` | RAM maximale (Go) des morceaux préparés en attente du modèle ; au-delà, le lot est traité par groupes |
| `--mask-only` | calcule seulement le masque : vidéo d'aperçu (zones en rouge) + `.masques.npz` |
| `--use-mask fichier.masques.npz` | réutilise un masque déjà vérifié |
| `--style bulle` / `texte` / `auto` | type de sous-titres : bulles blanches, texte sans bulle (à contour ou blanc fin), ou tout (défaut `auto`) |
| `--zone 55-95` | ne garde que les sous-titres dont le centre est dans cette bande verticale (en %) |
| `--dilate 4` | marge autour des sous-titres, en px |
| `--lora lightx2v` | LoRA de vitesse Apache-2.0 au lieu de CausVid (non commerciale) pour Wan 2.1 : ~25 % plus rapide, mais un peu plus de scintillement et de petits détails inventés (voir « Licences ») ; installée avec `install.ps1 -AvecLightx2v` |
| `--modele 2.2` | Wan 2.2 VACE Fun A14B au lieu de Wan 2.1 (installé avec `install.ps1 -Avec22`) : plus rapide, licence Apache-2.0 complète, mais peut inventer des lettres fantômes et aplatir des tissus |
| `--grain 0.5` | réinjecte du grain dans la zone effacée (0 par défaut) |
| `--profil amd` / `nvidia` | force les réglages d'une marque de carte (défaut : détection) |
| `--max-jetons 5000` | taille maximale d'un morceau (défaut 13 000 sur 24 Go, 7 000 en dessous) ; à baisser si la mémoire de la carte déborde |

Contrôle d'une sortie, sans autre outil : `.venv\Scripts\python.exe controle.py video_sans-sous-titres.mp4`. Il
affiche le texte encore lisible dans les zones effacées et écrit `video_sans-sous-titres.controle.jpg`, une planche
avant / après des instants où les zones effacées sont les plus grandes.

## Fonctionnement

1. **Lecture en mémoire** (ffmpeg), **découpage en plans** (coupes franches et jump cuts).
2. **Masques** : détection de texte RapidOCR (PP-OCR) sur la carte, une image sur deux ; un texte sur fond
   blanc fait masquer toute la bulle, un gros texte clair à contour sa boîte, un texte blanc fin sans contour
   (accroche en police fine, ombre légère) sa boîte s'il reste immobile sur au moins 3 images analysées voisines
   (un texte incrusté ne bouge pas, un tissu blanc ou un reflet si) ; le texte de la scène (étiquettes, bijoux) est
   ignoré ; une « ligne » plus haute que 15 % de l'image est une fausse détection (zone texturée, transition) et
   est rejetée ; union temporelle et dilatation.
3. **Effacement** : par défaut **Wan 2.1 VACE 14B** (GGUF Q8_0, LoRA CausVid v1.5 à 0,3, 6 étapes UniPC, CFG 1),
   le moteur de l'essai « H » préféré à l'œil : sur la vidéo 08, Wan 2.2 invente des lettres fantômes sur un
   débardeur (22 à 24 s) et aplatit un soutien-gorge (0 s), Wan 2.1 non. Le modèle (18,7 Go) tient entièrement
   sur la carte ; il traite tous les morceaux d'un groupe, puis quitte la carte pour le décodage.
   Avec `--modele 2.2` : Wan 2.2 VACE Fun A14B (deux experts GGUF Q8_0, LoRA lightx2v 4 étapes, CFG 1),
   **un expert à la fois** : l'expert « structure » traite tous les morceaux, puis l'expert « texture ».
   Chaque expert tient entièrement sur la carte (pas d'aller-retour avec la RAM). Les morceaux sont des fenêtres
   de ≤ 81 images dans un plan, recadrées serré autour des bulles (les bulles éloignées sont traitées à part).
   Un morceau trop grand pour la carte (plus de 13 000 jetons = images latentes x patchs de 16x16 px) est recoupé
   en fenêtres plus courtes : avec un expert chargé (19,6 Go), le pic mesuré est de 22,1 Go à 11 500 jetons et
   23,1 Go à 16 800 ; au-delà, Windows déborde en mémoire partagée et le calcul se traîne.
   Accélérations (les mêmes pour les deux moteurs), toutes vérifiées sur le banc d'essai (voir plus bas) :
   - calcul du modèle en fp16 avec accumulation fp16 (`torch.backends.cuda.matmul.allow_fp16_accumulation`) ;
   - compilation des blocs répétés du transformeur (`compile_repeated_blocks`, torch.compile dynamique) ;
     l'attention SageAttention (8 bits) reste hors du graphe compilé ;
   - lecture du fichier GGUF d'un seul bloc, sans recopie, dans de la mémoire verrouillée à sa taille exacte
     (`cudaHostRegister` ; copie DMA vers la carte). `torch.empty(pin_memory=True)` arrondit à la puissance de 2
     supérieure : 32 Gio verrouillés pour un expert de 18,7 Go, et deux tampons à la fois saturaient la RAM ;
   - le modèle (en 2.2 : l'expert « structure ») est lu pendant la lecture de la vidéo et les masques ; en 2.2,
     l'expert « texture » est lu pendant le calcul du premier ;
   - VAE en bf16, découpé en tuiles seulement pour les grandes zones ; import de diffusers en arrière-plan ;
     tokenizer et encodeur de texte chargés seulement si le prompt change (même cache pour les deux moteurs).

   La toute première exécution (ou après un nettoyage de `%TEMP%`) compile les noyaux : ~20 s de plus, une fois
   (cache dans `%TEMP%\torchinductor_<utilisateur>`).
4. **Recollage** uniquement dans le masque (bord adouci) : hors des sous-titres, l'image est celle d'origine.
5. **Encodage** H.264 NVENC + audio d'origine.

**Mode lot** (plusieurs vidéos) : chaque vidéo est lue, masquée et préparée (encodage VAE de ses morceaux), puis
ses images sont libérées ; le modèle (en 2.2 : les deux experts) passe ensuite une seule fois sur les morceaux de
toutes les vidéos du groupe ; enfin chaque vidéo est décodée, relue, recollée et encodée. Le moteur, la
compilation et le modèle ne sont chargés qu'une fois par groupe. Chaque morceau (Wan 2.1) ou chaque vidéo
(Wan 2.2) garde sa propre graine : le résultat d'une vidéo ne dépend pas des autres vidéos du lot. Une vidéo illisible est signalée et n'arrête pas le lot. Le temps indiqué pour chaque vidéo est la
somme de ses étapes plus sa part des étapes communes (au prorata de son temps de calcul).

## Performances mesurées (RTX 3090, vidéo 720x1280, 33,5 s, sous-titres sur tout le long)

| Version | Temps total | Par 10 s de vidéo |
|---|---|---|
| Wan 2.1 VACE 14B sous ComfyUI (premier essai) | 46 min | ~14 min |
| Wan 2.1 dans cet outil | 20,6 min | ~6,1 min |
| Wan 2.2 Q8 dans cet outil | 12,0 min | ~3,6 min |
| Wan 2.2 Q8 optimisé (avant la boucle de vitesse) | 10,6 min | ~3,2 min |
| Wan 2.2 Q8 après la boucle de vitesse (`--modele 2.2`) | 6,2 min | ~1,85 min |
| **Wan 2.1 Q8 + CausVid optimisé (moteur par défaut depuis le 08/12/2026)** | **8,0 min** | **~2,4 min** |
| Wan 2.1 Q8 + LoRA lightx2v (`--lora lightx2v`, Apache-2.0) | 6,1 min | ~1,8 min |

Wan 2.1 optimisé sur la vidéo 08 (s) : lecture 6, plans 3, masques 32, chargement du modèle 6, modèle
(18 morceaux) 340, préparation et décodage VAE ~87, recollage 4, encodage 2 ; total 482,2 s. Face au rendu « H » d'avant
l'optimisation (même modèle, 20,6 min), le garde-fou sur la vidéo entière passe : texture 1,075 contre 1,066,
scintillement p50/p90 1,026/1,946 contre 1,027/1,941, aucun mot, PSNR dans la zone effacée 36,3 dB (21,4 dB
pour Wan 2.2) ; aucune lettre fantôme ni aplat à l'œil, y compris sur les 6 images les plus éloignées de « H ».

Mode lot, mesuré sur 4 extraits de 10 s (3 avec bulles en 720x1280, 1 sans sous-titre en 576x1024) :
4 passages séparés 418,0 s (136,6 + 138,4 + 122,1 + 20,9) contre 355,1 s en un lot (−15 %). Sorties du lot
identiques au bit près pour 2 extraits sur 4 ; pour les 2 autres, PSNR de 37,2 et 36,7 dB dans la zone effacée
(blocs compilés partagés entre vidéos, donc ordre de calcul légèrement différent) et garde-fou qualité réussi.
Le gain vient des chargements communs (moteur, compilation, experts), environ 20 s par vidéo en plus.

Détail de Wan 2.2 après la boucle (s) : lecture 5, plans 3, masques 34, chargement des experts 9 + 6,
expert « structure » 113, expert « texture » 106, décodage 39, recollage 5, encodage 3.

Qualité (jugement à l'aveugle par un modèle vision local, /5) : Wan 2.1 4,67 à 4,89 ; Wan 2.2 4,78.
Aucun mot résiduel détecté par OCR. Après la boucle de vitesse, le garde-fou qualité passe face à la version
d'avant : texture de la zone effacée 0,964 contre 0,964, scintillement p50/p90 0,998/1,932 contre 0,993/1,918,
PSNR dans la zone effacée 34,8 dB.

## Banc d'essai (vitesse et qualité)

`bench\mesurer.py <nom_essai>` lance l'outil sur `bench\extrait_10s.mp4`, relève les temps par étape, passe le
garde-fou qualité `bench\garde_qualite.py` et ajoute une ligne à `bench\resultats.tsv`. Le garde-fou compare la
sortie à `bench\reference.mp4` (Wan 2.2 d'avant les optimisations), ou à `bench\reference_21.mp4` (Wan 2.1, ancien
moteur morceau par morceau) avec la variable d'environnement `BANC_REF=_21`. Pour Wan 2.1, les réglages de vitesse
se testent sans toucher au code avec la variable `CV21` (ex. `CV21=dt=bf16,vae=fp32,compile=0`), et `CV21_ANCIEN=1`
relance l'ancien moteur. Il passe si le PSNR dans le masque est d'au moins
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

Optimisation de Wan 2.1 du 08/12/2026 sur l'extrait de 10 s : 324,9 s → 175,3 s (−46 %), garde-fou réussi à
chaque étape (PSNR dans la zone effacée ≥ 40 dB face à l'ancien moteur : identique à l'œil).

| Essai (Wan 2.1) | Temps | Décision |
|---|---|---|
| ancien moteur (morceau par morceau, encodeur de texte rechargé) | 324,9 s | référence |
| nouveau moteur, réglages de l'ancien (préparer / débruiter / décoder) | 339,3 s | image identique au bit près |
| VAE en bf16, tuiles seulement pour les grandes zones | 263,7 s | gardé |
| lecture GGUF rapide en mémoire verrouillée, préchargée pendant les masques | 250,5 s | gardé |
| fp16 + accumulation fp16 | 207,9 s | gardé |
| compilation des blocs (à froid / à chaud) | 202,7 s / 172,5 s | gardé |
| contrôle : réglages par défaut, nouveau passage | 175,3 s | reproductible |
| LoRA lightx2v (Apache-2.0) à la place de CausVid, 4 étapes, pas officiels | 153,1 s (compilation à froid) | option `--lora lightx2v` |

## Pistes de vitesse testées et écartées (RTX 3090)

| Piste | Résultat |
|---|---|
| INT8 W8A8 (`torch._int_mm`) | 62 à 67 TOPS contre 106 à 126 TFLOPS en fp16 avec accumulation fp16 : plus lent |
| Compilation du VAE | 355,7 s à froid, 237,9 s à chaud contre 144,8 s, et gêne la compilation du transformeur |
| Un seul passage VAE pour les deux encodages (lot de 2) | 211,3 s contre 144,8 s |
| OCR des masques une image sur trois | aucun gain (140,3 s contre 140,5 s) : on garde une image sur deux |
| SageAttention 2 (roues Windows non officielles), fastvae, poids INT8 communautaires | sources non vérifiables ou inadaptées : non installés |

## Limites connues (lot des 10 vidéos FR, 08/12/2026)

- Grande zone masquée avec peu de contexte autour (bulle de commentaire, bandeau promo, bulle de plusieurs lignes
  couvrant la moitié du morceau) : le modèle peut inventer un sujet (visage) ou ne pas repeindre (aplat gris),
  surtout dans les premières images d'un morceau.
- Plan très court (3 images) : invention possible (visage sur la 06, images 0 à 2).
- Bord de bulle à plusieurs lignes ou emoji hors masque : restes blancs.
- Objet immobile de la scène pris pour un texte à contour (purificateur d'air, objet posé sur un lit) : zone
  redessinée sans raison, parfois en tache grise.
- Pistes à évaluer : contexte proportionnel à la taille de la zone (marge), contexte en tête de morceau
  (`Vace22.TETE`, essai mitigé), plans très courts traités à part, masque de bulle plus large.

## Licences

- Wan 2.2 VACE Fun A14B, Wan 2.1 VACE, LoRA lightx2v : **Apache-2.0** (usage commercial libre).
- **LoRA CausVid du moteur par défaut (Wan 2.1) : CC BY-NC 4.0, usage non commercial.** Elle est extraite de
  CausVid (tianweiy) / lightx2v Wan2.1-T2V-14B-CausVid, tous deux sous CC BY-NC 4.0 (vérifié le 08/12/2026).
- Pour une pub (usage commercial) : `--lora lightx2v` (LoRA officielle `lightx2v/Wan2.1-Distill-Loras`,
  Apache-2.0, réglage officiel : force 1, 4 étapes, pas 1000/750/500/250 décalés de 5, sans CFG) ou
  `--modele 2.2`, tous deux entièrement en Apache-2.0. Test du 08/12/2026 sur la vidéo 08 complète : 6,1 min
  (contre 8,0 avec CausVid), aucune lettre fantôme, aucun mot lu, texture 1,047 contre 1,066 pour « H », mais
  scintillement médian 1,099 contre 1,027 (garde-fou échoué de 0,001) et, sur les 3 premières images, un fermoir
  et un point blanc inventés sur le soutien-gorge.
- RapidOCR / PP-OCR : Apache-2.0.

## Carte AMD (Radeon, Windows 11)

AMD publie PyTorch pour ses cartes sous Windows (ROCm, index `https://stable.repo.amd.com/rocm/whl-next/`) ; la
RX 6900 XT (gfx1030) y figure comme « compilée, testée, prête » dans
[TheRock](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md). Le profil AMD de l'outil a été écrit le
08/12/2026 sans carte AMD pour l'essayer : **il est à valider au premier essai**. Il change ceci (voir
`sous_titres/materiel.py`) :

- pas de Triton sous Windows pour AMD : ni compilation des blocs, ni SageAttention ;
- pas de noyau d'attention fusionné sur les RX 6000 : l'attention est calculée par blocs de requêtes
  (`vace._sdpa_blocs`), sinon PyTorch matérialiserait une matrice de plusieurs Go par couche ;
- modèle Wan 2.1 VACE 14B en **Q4_K_M** (11,6 Go) sur une carte de moins de 22 Go, morceaux plafonnés à 7 000 jetons ;
- fichier GGUF lu sans copie (fichier mappé) et encodeur de texte chargé directement sur la carte : peu de RAM ;
- VAE en fp32 découpé en tuiles ; vidéo encodée par AMD AMF (`h264_amf`), sinon x264.

**Installation de zéro sur le PC AMD** (tout se télécharge) :

1. Windows 11 : pilote AMD Adrenalin à jour ; fichier d'échange géré par Windows (au moins 32 Go libres sur le
   disque) ; environ 40 Go d'espace pour l'outil.
2. Outils, chacun dans PowerShell : `winget install Git.Git`, `winget install GitHub.cli`,
   `winget install Python.Python.3.12`, `winget install astral-sh.uv`, `winget install Gyan.FFmpeg`. Claude Code :
   `irm https://claude.ai/install.ps1 | iex` (ou l'application Claude), puis connexion au compte.
3. Télécharger l'outil (dépôt GitHub privé https://github.com/JamesBratz/clean-video) : `gh auth login` (répondre
   oui à « Authenticate Git with your GitHub credentials »), puis
   `gh repo clone JamesBratz/clean-video D:\AI-models\clean-video`.
4. Installer : `powershell -ExecutionPolicy Bypass -File D:\AI-models\clean-video\install.ps1 -Amd -Skill`. PyTorch
   ROCm pour la carte (`-Gfx gfx1030` par défaut ; gfx1100 pour une RX 7900, gfx1201 pour une RX 9070), les
   bibliothèques, environ 24 Go de modèles (Wan 2.1 VACE Q4_K_M, encodeur de texte, VAE, LoRA CausVid), et le
   skill Claude Code `effacer-sous-titres` (option `-Skill`, chemin de l'outil inscrit dedans).
5. Premier essai, autres logiciels fermés : `--mask-only` sur une pub, puis un extrait de 10 s. La première fois,
   l'encodeur de texte tourne une seule fois (son résultat est gardé dans `weights\cache_prompt_*.pt` ; on peut
   ensuite supprimer `weights\wan-vace-14b\text_encoder`, 11 Go) et ROCm prépare ses noyaux : c'est plus long.
6. À vérifier pendant cet essai : la ligne « Wan 2.1 VACE 14B prêt (profil amd, GGUF Q4_K_M, ... attention PyTorch
   par blocs) », la mémoire de la carte (Gestionnaire des tâches, onglet Performances), puis le résultat avec
   `controle.py`. Si la mémoire de la carte déborde : `--max-jetons 5000`, puis 4000.
7. Noter dans le skill (`%USERPROFILE%\.claude\skills\effacer-sous-titres\SKILL.md`) la durée mesurée par
   tranche de 10 s de vidéo.

## Installation

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1          # carte NVIDIA 24 Go
powershell -ExecutionPolicy Bypass -File install.ps1 -Amd     # carte AMD Radeon (voir « Carte AMD »)
```

Option `-Skill` : installe aussi le skill Claude Code `effacer-sous-titres` à partir de `skill\SKILL.md` (le
skill existant est gardé en `SKILL.md.ancien`). Option `-Quant` : autre quantification GGUF de Wan 2.1 VACE.

Environ 31 Go de poids (encodeur de texte 11 Go, Wan 2.1 VACE 18,7 Go, VAE, LoRA CausVid). Options :
`-AvecLightx2v` (LoRA Apache-2.0, 0,6 Go, pour `--lora lightx2v`) et `-Avec22` (deux experts Wan 2.2 de 18,7 Go,
pour `--modele 2.2`). Le 08/12/2026, seuls les poids du moteur par défaut ont été gardés sur ce PC : les deux
options Apache-2.0 demandent de relancer `install.ps1` avec leur option avant usage. Le texte du prompt est
encodé une fois puis mis en cache (`weights\cache_prompt_*.pt`) : l'encodeur n'est rechargé que si le prompt change.
Mémoire : pic mesuré ~23 Go de RAM (le fichier d'un expert, 18,7 Go, est lu en mémoire verrouillée), 24 Go de VRAM.
Laisser Windows gérer le fichier d'échange : la mémoire engagée du processus monte jusqu'à ~45 Go.
