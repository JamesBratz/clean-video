---
name: "effacer-sous-titres"
description: "Effacer les sous-titres incrustés (bulles blanches TikTok/Reels ou texte clair à contour) d'une ou plusieurs vidéos, en local, avec l'outil clean-video (Wan 2.1 VACE 14B + LoRA CausVid, carte NVIDIA ou AMD). À utiliser dès qu'on demande d'enlever, supprimer, effacer ou nettoyer les sous-titres, captions, textes incrustés ou bulles d'une vidéo, ou de préparer une version « sans sous-titres » d'une pub (la sienne ou celle d'un concurrent pour la retravailler), même sans nommer l'outil. Pas pour les logos ou filigranes fixes d'une autre nature."
---

# Effacer les sous-titres d'une vidéo (clean-video)

Outil local : `{{CLEAN_VIDEO}}\clean_video.py`, environnement `{{CLEAN_VIDEO}}\.venv`. Tout tourne hors ligne :
rien n'est envoyé sur Internet. Répondre à l'utilisateur en français.

## 1. Avant de lancer

- **Un seul calcul sur la carte graphique à la fois.** Vérifier qu'elle est libre (fonctionne sur NVIDIA et AMD) :

  ```powershell
  & "{{CLEAN_VIDEO}}\.venv\Scripts\python.exe" -c "import torch; l, t = torch.cuda.mem_get_info(); print(round((t - l) / 1e9, 1), 'Go occupes sur', round(t / 1e9, 1))"
  ```

  Si un autre programme occupe plus de 2 à 3 Go (l'affichage de Windows en prend environ 1), attendre.
- **Vidéo inhabituelle** (texte sans bulle, beaucoup de texte dans la scène) : vérifier d'abord la détection avec
  `--mask-only` (vidéo d'aperçu, zones à effacer en rouge, environ 1 min).
- **Mémoire vive limitée (16 Go)** : fermer les gros logiciels avant de lancer ; laisser Windows gérer le fichier
  d'échange.

## 2. Lancer

```powershell
& "{{CLEAN_VIDEO}}\.venv\Scripts\python.exe" "{{CLEAN_VIDEO}}\clean_video.py" "<video.mp4 ou dossier>"
```

- Toujours en arrière-plan (`run_in_background`), en suivant le journal.
- Sortie : `<nom>_sans-sous-titres.mp4` à côté de la source, son d'origine recopié, plus `<sortie>.masques.npz`
  (masque réutilisable) et `<sortie>.rapport.json` (temps par étape, licence).
- **Plusieurs vidéos : une seule commande** (fichiers listés ou dossier) ; le modèle n'est chargé qu'une fois par
  groupe. Avec 16 Go de RAM, ajouter `--lot-go 2`. `--reprendre` relance un lot interrompu sans refaire les vidéos
  terminées. Une vidéo sans sous-titres est simplement copiée.
- Le profil de la carte (NVIDIA ou AMD) est détecté seul ; il apparaît dans le journal (« Wan 2.1 VACE 14B prêt
  (profil ...) »).
- **Durée mesurée sur ce PC** : à compléter après le premier essai (minutes par tranche de 10 s de vidéo
  sous-titrée). La toute première exécution est plus longue (préparation des noyaux de calcul), une seule fois.
- **Si la mémoire de la carte déborde** (erreur « out of memory », ou calcul anormalement lent) : relancer avec
  `--max-jetons 5000`, puis 4000 si besoin (morceaux plus petits, un peu plus lent).

## 3. Options utiles

| Option | Quand |
|---|---|
| `--mask-only` | vérifier la détection sur une vidéo nouvelle ou inhabituelle |
| `--use-mask <x.masques.npz>` | réutiliser un masque déjà vérifié |
| `--style bulle` | seulement les sous-titres sur fond blanc (du texte de la scène est pris à tort) |
| `--style texte` | sous-titres sans bulle (texte blanc ou jaune à contour, accroche en texte fin) |
| `--zone 55-95` | limiter à une bande verticale (en % de la hauteur) |
| `--dilate 6` | marge plus large si un contour ou une ombre de lettre reste visible |
| `--max-jetons 5000` | morceaux plus petits si la mémoire de la carte déborde |

## 4. Vérifier le résultat

1. Lancer le contrôle :

   ```powershell
   & "{{CLEAN_VIDEO}}\.venv\Scripts\python.exe" "{{CLEAN_VIDEO}}\controle.py" "<sortie_sans-sous-titres.mp4>"
   ```

   Il affiche le texte encore lisible dans les zones effacées (seul du texte de la scène peut rester : étiquette,
   bijou ; aucun mot des sous-titres) et écrit `<sortie>.controle.jpg`, une planche avant / après.
2. Regarder la planche (outil Read sur le .jpg) : mains, tissu, peau, taches grises, lettres fantômes, visages
   inventés. Signaler ce qui reste visible, avec l'instant, plutôt que de dire « parfait ».
3. Lire `<sortie>.rapport.json` : nombre d'images traitées, temps par étape, licence.
4. Rendre à l'utilisateur : chemin de chaque vidéo, temps total et par tranche de 10 s, défauts vus, et la licence
   lue dans le rapport (la LoRA CausVid est sous CC BY-NC 4.0, non commerciale : la citer, sans bloquer).

## 5. En cas de problème

- « n'est pas installé » : lancer `{{CLEAN_VIDEO}}\install.ps1` (avec `-Amd` sur une carte AMD), après accord
  de l'utilisateur (environ 24 à 31 Go de téléchargement).
- Lenteur anormale : un autre programme utilise la carte, ou la mémoire de la carte déborde (`--max-jetons`).
- Sous-titres non détectés : `--mask-only` pour voir ; essayer `--style texte` ou `--dilate 8`.
- Texte de la scène effacé à tort : `--style bulle` ou `--zone`.
