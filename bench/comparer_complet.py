"""Garde-fou qualité sur une vidéo complète : compare une sortie candidate à une sortie de référence
(mêmes mesures que garde_qualite.py, calculées sur les deux, dans les masques de la référence).
Usage : python comparer_complet.py <source.mp4> <reference.mp4> <reference.masques.npz> <candidat.mp4>
"""
import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
sys.path.insert(0, str(ICI))
from garde_qualite import mesures, psnr_masque  # noqa: E402
from sous_titres import masques as M, plans as P, video as V  # noqa: E402


def main():
    src, ref, msq, cand = (Path(x) for x in sys.argv[1:5])
    from rapidocr import EngineType, RapidOCR
    ocr = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error",
                           "Det.engine_type": EngineType.TORCH, "Rec.engine_type": EngineType.TORCH,
                           "EngineConfig.torch.use_cuda": True})
    source = V.lire(src, V.sonder(src))
    masques = M.charger(msq)
    plans = P.detecter(source)
    r = V.lire(ref, V.sonder(ref))
    c = V.lire(cand, V.sonder(cand))
    m_ref, m_cand = mesures(r, source, masques, plans, ocr), mesures(c, source, masques, plans, ocr)
    tol = {
        "mots": m_cand["mots"] <= m_ref["mots"],
        "texture": abs(m_cand["texture"] - m_ref["texture"]) <= 0.07 * m_ref["texture"],
        "scint_p50": m_cand["scint_p50"] <= m_ref["scint_p50"] * 1.05 + 0.02,
        "scint_p90": m_cand["scint_p90"] <= m_ref["scint_p90"] * 1.07 + 0.03,
    }
    res = {"reference": m_ref, "candidat": m_cand, "psnr_masque": psnr_masque(c, r, masques), "detail": tol,
           "verdict": "PASS" if all(tol.values()) else "FAIL"}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
