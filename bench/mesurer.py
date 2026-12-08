"""Banc d'essai : lance l'outil sur l'extrait de 10 s, relève les temps, passe le garde-fou qualité,
et ajoute une ligne à bench/resultats.tsv.
Usage : python bench/mesurer.py <nom_essai> [--reference] [options supplémentaires de clean_video.py]
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ICI = Path(__file__).resolve().parent
OUTIL = ICI.parent
PY = OUTIL / ".venv" / "Scripts" / "python.exe"


def main():
    nom = sys.argv[1]
    creer_ref = "--reference" in sys.argv
    extra = [x for x in sys.argv[2:] if x != "--reference"]
    if "--modele" not in extra:  # le moteur suit le jeu de référence (Wan 2.1 est le défaut de l'outil depuis le 08/12)
        extra += ["--modele", "2.1" if os.environ.get("BANC_REF") == "_21" else "2.2"]
    sortie = ICI / "sorties" / f"{nom}.mp4"
    log = ICI / "sorties" / f"{nom}.log"
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([str(PY), str(OUTIL / "clean_video.py"), str(ICI / "extrait_10s.mp4"), "-o", str(sortie)] + extra,
                           stdout=f, stderr=subprocess.STDOUT, cwd=OUTIL)
    if r.returncode != 0 or not sortie.exists():
        print(f"TEMPS=CRASH (code {r.returncode}, voir {log})")
        return
    rap = json.load(open(sortie.with_suffix(".rapport.json"), encoding="utf-8"))
    if creer_ref:
        jeu = os.environ.get("BANC_REF", "")
        shutil.copy(sortie, ICI / f"reference{jeu}.mp4")
        shutil.copy(sortie.with_suffix(".masques.npz"), ICI / f"reference{jeu}.masques.npz")
    g = subprocess.run([str(PY), str(ICI / "garde_qualite.py"), str(sortie)] + (["--reference"] if creer_ref else []),
                       capture_output=True, text=True, cwd=OUTIL)
    lignes = [l for l in g.stdout.splitlines() if l.strip()]
    qual = next((l.split("=", 1)[1] for l in lignes if l.startswith("QUALITE=")), "ERREUR")
    det = {}
    for l in lignes:
        if l.startswith("{"):
            det = json.loads(l)
    det = det.get("reference", det) if creer_ref else det
    ligne = [nom, f"{rap['total']:.1f}", f"{rap['secondes'].get('effacement', 0):.1f}", qual,
             str(det.get("psnr_masque", "")), str(det.get("texture", "")), str(det.get("scint_p50", "")),
             str(det.get("scint_p90", "")), str(det.get("mots", "")), json.dumps(rap["secondes"], ensure_ascii=False)]
    tsv = ICI / "resultats.tsv"
    if not tsv.exists():
        tsv.write_text("essai\ttotal_s\teffacement_s\tqualite\tpsnr_masque\ttexture\tscint_p50\tscint_p90\tmots\tdetail\n", encoding="utf-8")
    with open(tsv, "a", encoding="utf-8") as f:
        f.write("\t".join(ligne) + "\n")
    print(f"TEMPS={rap['total']:.1f}")
    print(f"QUALITE={qual}")
    print("DETAIL=" + json.dumps(rap["secondes"], ensure_ascii=False))
    if g.returncode != 0:
        print("GARDE_ERREUR=" + g.stderr[-1500:])
    print(f"(banc {time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
