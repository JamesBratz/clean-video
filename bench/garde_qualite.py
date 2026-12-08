"""Garde-fou qualité : compare une sortie candidate à la sortie de référence, sur les zones effacées.

Mesures (dans les masques de la référence) :
  - psnr_masque : écart pixel à la référence (>= 38 dB = visuellement identique)
  - texture     : énergie du laplacien dans la zone / anneau autour dans la source (médiane)
  - scint_p50/p90 : variation image à image dans la zone / celle de la scène autour (dans chaque plan)
  - mots        : lignes de texte lues par OCR (détection + reconnaissance) dans les zones effacées
Verdict PASS si identique (psnr >= 38) ou si toutes les mesures restent dans la tolérance de la référence.
Usage : python garde_qualite.py <candidat.mp4> [--reference]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
from sous_titres import masques as M, plans as P, video as V  # noqa: E402

SOURCE = ICI / "extrait_10s.mp4"
_JEU = os.environ.get("BANC_REF", "")  # jeu de référence : "" (Wan 2.2) ou "_21" (Wan 2.1)
REF = ICI / f"reference{_JEU}.mp4"
REF_MASQ = ICI / f"reference{_JEU}.masques.npz"
REF_MET = ICI / f"reference{_JEU}_metriques.json"
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))


def lap(img):
    return np.abs(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F))


def mesures(sortie, source, masques, plans, ocr):
    n = min(len(sortie), len(source))
    debut = {a for a, b in plans}
    tex, flk, mots = [], [], 0
    prec = None
    for i in range(n):
        m = masques[i]
        if not m.any():
            prec = None
            continue
        dedans = cv2.erode(m, K9) > 0
        anneau = (cv2.dilate(m, K41) > 0) & ~(cv2.dilate(m, K9) > 0)
        go = cv2.cvtColor(source[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gs = cv2.cvtColor(sortie[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if dedans.sum() > 200 and anneau.sum() > 200:
            tex.append(lap(sortie[i])[dedans].mean() / max(1e-3, lap(source[i])[anneau].mean()))
            if prec is not None and i not in debut:
                commun = dedans & prec[2]
                if commun.sum() > 200:
                    flk.append(np.abs(gs - prec[0])[commun].mean() / max(0.5, np.abs(go - prec[1])[anneau].mean()))
        prec = (gs, go, dedans)
        if i % 3 == 0:  # OCR complet (détection + lecture) dans la zone effacée
            ys, xs = np.where(m > 0)
            y0, y1, x0, x1 = max(0, ys.min() - 6), ys.max() + 7, max(0, xs.min() - 6), xs.max() + 7
            r = ocr(sortie[i, y0:y1, x0:x1], use_det=True, use_cls=False, use_rec=True)
            for b, txt, sc in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
                b = np.asarray(b)
                bx0, by0, bx1, by1 = int(b[:, 0].min()) + x0, int(b[:, 1].min()) + y0, int(b[:, 0].max()) + x0, int(b[:, 1].max()) + y0
                z = m[by0:by1, bx0:bx1]
                if len(txt.strip()) >= 3 and sc >= 0.7 and z.size and (z > 0).mean() > 0.5:
                    mots += 1
    return {"texture": round(float(np.median(tex)), 3), "scint_p50": round(float(np.median(flk)), 3),
            "scint_p90": round(float(np.percentile(flk, 90)), 3), "mots": mots}


def psnr_masque(a, b, masques):
    se, cnt = 0.0, 0
    for i in range(min(len(a), len(b))):
        m = masques[i]
        if not m.any():
            continue
        z = cv2.dilate(m, K7) > 0
        d = a[i][z].astype(np.float32) - b[i][z].astype(np.float32)
        se += float((d * d).sum())
        cnt += d.size
    mse = se / max(1, cnt)
    return 99.0 if mse == 0 else round(10 * np.log10(255 * 255 / mse), 2)


def main():
    cand = Path(sys.argv[1])
    creer_ref = "--reference" in sys.argv
    from rapidocr import EngineType, RapidOCR
    ocr = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error",
                           "Det.engine_type": EngineType.TORCH, "Rec.engine_type": EngineType.TORCH,
                           "EngineConfig.torch.use_cuda": True})
    info = V.sonder(SOURCE)
    source = V.lire(SOURCE, info)
    masques = M.charger(REF_MASQ)
    plans = P.detecter(source)
    sortie = V.lire(cand, V.sonder(cand))
    met = mesures(sortie, source, masques, plans, ocr)
    if creer_ref:
        json.dump(met, open(REF_MET, "w"), indent=1)
        print(json.dumps({"reference": met}))
        print("QUALITE=REFERENCE")
        return
    ref = json.load(open(REF_MET))
    ref_vid = V.lire(REF, V.sonder(REF))
    met["psnr_masque"] = psnr_masque(sortie, ref_vid, masques)
    identique = met["psnr_masque"] >= 38
    tol = {
        "mots": met["mots"] <= ref["mots"],
        "texture": abs(met["texture"] - ref["texture"]) <= 0.07 * ref["texture"],
        "scint_p50": met["scint_p50"] <= ref["scint_p50"] * 1.05 + 0.02,
        "scint_p90": met["scint_p90"] <= ref["scint_p90"] * 1.07 + 0.03,
    }
    met["verdict_detail"] = tol
    met["verdict"] = "PASS" if identique or all(tol.values()) else "FAIL"
    met["reference"] = ref
    json.dump(met, open(cand.with_suffix(".qualite.json"), "w"), indent=1)
    print(json.dumps(met, ensure_ascii=False))
    print(f"QUALITE={met['verdict']}")


if __name__ == "__main__":
    main()
