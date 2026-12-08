"""Contrôle d'une vidéo nettoyée par clean-video, sans autre outil (fonctionne sur carte NVIDIA, AMD ou sans carte).

Usage : python controle.py <video_sans-sous-titres.mp4> [--pas 6] [--images 4]

Lit <sortie>.masques.npz et <sortie>.rapport.json (chemin de la vidéo source), puis :
  1. lit le texte restant dans les zones effacées (OCR complet RapidOCR, une image sur `pas`) et l'affiche :
     un sous-titre bien effacé ne laisse aucune ligne ; du texte de la scène (étiquette, bijou) peut apparaître ;
  2. écrit <sortie>.controle.jpg : `images` instants où les zones effacées sont les plus grandes, source à gauche,
     sortie à droite, recadrés sur la zone (à regarder : mains, tissu, peau, taches grises, lettres fantômes).
Les vidéos sont lues image par image (peu de mémoire).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sous_titres import masques as M, video as V  # noqa: E402


def images(chemin, info):
    """Générateur des images BGR d'une vidéo, une par une."""
    w, h = info["largeur"], info["hauteur"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(chemin), "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-fps_mode", "passthrough", "-"], stdout=subprocess.PIPE)  # mêmes images que video.lire
    taille = w * h * 3
    try:
        while True:
            b = p.stdout.read(taille)
            if len(b) < taille:
                break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


def boite(m, marge, h, w):
    ys, xs = np.where(m > 0)
    return max(0, ys.min() - marge), min(h, ys.max() + 1 + marge), max(0, xs.min() - marge), min(w, xs.max() + 1 + marge)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sortie")
    p.add_argument("--pas", type=int, default=6, help="OCR une image sur N (défaut 6, soit 5 par seconde à 30 i/s)")
    p.add_argument("--images", type=int, default=4, help="nombre d'instants de la planche (défaut 4)")
    a = p.parse_args()
    sortie = Path(a.sortie)
    masques = M.charger(sortie.with_suffix(".masques.npz"))
    rap = sortie.with_suffix(".rapport.json")
    source = Path(json.load(open(rap, encoding="utf-8"))["entree"]) if rap.exists() else None
    info = V.sonder(sortie)
    n = min(len(masques), info.get("images", len(masques)) or len(masques))
    actives = [i for i in range(n) if masques[i].any()]
    if not actives:
        print("aucune zone effacée (vidéo sans sous-titres : copie)")
        return
    # instants de la planche : la plus grande zone effacée dans chaque tranche de temps
    tranches = np.array_split(np.array(actives), a.images)
    choix = sorted({int(t[np.argmax([masques[i].sum() for i in t])]) for t in tranches if len(t)})

    from rapidocr import RapidOCR
    ocr = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error"})
    lignes, vues = [], {}
    h, w = info["hauteur"], info["largeur"]
    for i, img in enumerate(images(sortie, info)):
        if i >= n:
            break
        m = masques[i]
        if i in choix:
            vues[i] = img.copy()
        if not m.any() or i % a.pas:
            continue
        y0, y1, x0, x1 = boite(m, 6, h, w)
        r = ocr(img[y0:y1, x0:x1], use_det=True, use_cls=False, use_rec=True)
        for b, txt, sc in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
            b = np.asarray(b)
            bx0, by0 = int(b[:, 0].min()) + x0, int(b[:, 1].min()) + y0
            bx1, by1 = int(b[:, 0].max()) + x0, int(b[:, 1].max()) + y0
            z = m[by0:by1, bx0:bx1]
            if len(txt.strip()) >= 3 and sc >= 0.7 and z.size and (z > 0).mean() > 0.5:
                lignes.append((i, txt, round(float(sc), 2)))
    sources = {}
    if source and source.exists():
        for i, img in enumerate(images(source, V.sonder(source))):
            if i in choix:
                sources[i] = img.copy()
            if i >= max(choix):
                break
    rangs = []
    for i in choix:
        if i not in vues:
            continue
        y0, y1, x0, x1 = boite(masques[i], 60, h, w)
        cols = ([sources[i][y0:y1, x0:x1], np.full((y1 - y0, 6, 3), 255, np.uint8)] if i in sources else [])
        r = np.hstack(cols + [vues[i][y0:y1, x0:x1]])
        cv2.putText(r, f"#{i}  {i / info['fps']:.1f} s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        r = cv2.resize(r, (900, max(1, int(r.shape[0] * 900 / r.shape[1]))))
        rangs += [r, np.zeros((8, 900, 3), np.uint8)]
    planche = sortie.with_suffix(".controle.jpg")
    if rangs:
        cv2.imwrite(str(planche), np.vstack(rangs), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"zones effacées : {len(actives)} images sur {n}")
    if lignes:
        print(f"texte lu dans les zones effacées ({len(lignes)} lignes) :")
        for i, txt, sc in lignes[:40]:
            print(f"  image {i} ({i / info['fps']:.1f} s) : {txt!r} (confiance {sc})")
    else:
        print("aucun texte lu dans les zones effacées")
    fps = info["fps"]
    instants = ", ".join(f"{i / fps:.1f} s" for i in choix)
    print(f"planche : {planche}  (instants : {instants})")


if __name__ == "__main__":
    main()
