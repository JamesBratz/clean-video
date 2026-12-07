"""Orchestration : lecture -> plans -> masques -> effacement Wan VACE par morceaux -> recollage dans le masque
(+ grain optionnel) -> encodage avec l'audio d'origine. Tout reste en mémoire, aucun fichier intermédiaire."""
import json
import time
from pathlib import Path

import numpy as np

from . import bandes, composition, masques as M, plans as P, video as V

OUTIL = Path(__file__).resolve().parents[1]
POIDS = OUTIL / "weights"


class Chrono:
    def __init__(self):
        self.t0 = time.time()
        self.etapes = {}

    def __call__(self, nom, debut):
        self.etapes[nom] = round(time.time() - debut, 1)

    def total(self):
        return round(time.time() - self.t0, 1)


def _moteur(a, journal):
    if a.modele == "2.2":
        if not any((POIDS / "wan22-vace-fun" / "HighNoise").glob("*.gguf")):
            raise SystemExit("Wan 2.2 VACE Fun n'est pas installé : lancer install.ps1")
        from .moteurs.vace22 import Vace22
        return Vace22(POIDS, etapes=a.etapes, sage=not a.no_sage, journal=journal)
    if not (POIDS / "Wan2.1_14B_VACE-Q8_0.gguf").exists():
        raise SystemExit("Wan 2.1 VACE n'est pas installé : utiliser --modele 2.2 (ou install.ps1 -Avec21)")
    from .moteurs.vace import Vace
    return Vace(POIDS, etapes=a.etapes, sage=not a.no_sage, version="2.1", journal=journal)


def executer(a, journal=print):
    ch = Chrono()
    entree = Path(a.entree)
    sortie = Path(a.sortie) if a.sortie else entree.with_name(entree.stem + ("_masque.mp4" if a.mask_only else "_sans-sous-titres.mp4"))
    rapport = {"entree": str(entree), "sortie": str(sortie), "moteur": "masque seul" if a.mask_only else f"Wan {a.modele} VACE"}
    if not a.mask_only and a.modele == "2.2":  # lecture de l'expert structure en arrière-plan pendant les masques
        from .gguf_rapide import precharger
        from .moteurs.vace22 import Vace22
        try:
            precharger(Vace22.fichier_expert(POIDS, "HighNoise"))
        except IndexError:
            pass
        import threading  # import de diffusers (~7 s) en arrière-plan pendant la lecture et les masques

        def _importer():
            import diffusers  # noqa: F401
            from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,  # noqa: F401
                                   GGUFQuantizationConfig, WanVACEPipeline, WanVACETransformer3DModel)
        threading.Thread(target=_importer, daemon=True).start()

    t = time.time()
    info = V.sonder(entree)
    images = V.lire(entree, info)
    n = len(images)
    ch("lecture", t)
    journal(f"  vidéo : {info['largeur']}x{info['hauteur']}, {n} images, {info['fps']:.2f} i/s ({info['duree']:.1f} s)")

    t = time.time()
    plans = P.detecter(images)
    ch("plans", t)
    journal(f"  plans : {len(plans)}")

    t = time.time()
    if a.use_mask:
        masques = M.charger(a.use_mask)
        if masques.shape[0] != n:
            raise SystemExit(f"le masque a {masques.shape[0]} images, la vidéo {n}")
        rapport["masques"] = {"source": a.use_mask}
    else:
        zone = tuple(float(x) for x in a.zone.split("-")) if a.zone else None
        masques, rapport["masques"] = M.calculer(images, style=a.style, dilatation=a.dilate, zone=zone, journal=journal)
        M.sauver(masques, sortie.with_suffix(".masques.npz"))
    ch("masques", t)

    if a.mask_only:
        t = time.time()
        V.ecrire(M.apercu(images, masques), sortie, info, source_audio=entree)
        ch("encodage", t)
        rapport.update(secondes=ch.etapes, total=ch.total())
        return _fin(rapport, sortie, journal)

    if not masques.any():
        journal("  aucun sous-titre détecté : copie de la vidéo sans modification")
    morceaux = bandes.decouper(masques, plans, max_f=81, recouv=a.recouv, marge=a.marge)
    pred = images.copy()

    if morceaux:
        t = time.time()
        moteur = _moteur(a, journal)
        rapport["licence"] = moteur.licence
        ch("chargement", t)
        t = time.time()
        if hasattr(moteur, "effacer_lot"):  # un expert à la fois sur tous les morceaux
            lots = [(images[mo["a"]:mo["b"], mo["y0"]:mo["y1"], mo["x0"]:mo["x1"]],
                     masques[mo["a"]:mo["b"], mo["y0"]:mo["y1"], mo["x0"]:mo["x1"]]) for mo in morceaux]
            for mo, res in zip(morceaux, moteur.effacer_lot(lots)):
                composition.poser_morceau(pred, res, mo, a.recouv)
            del lots
        else:
            for k, mo in enumerate(morceaux):
                y0, y1, x0, x1 = mo["y0"], mo["y1"], mo["x0"], mo["x1"]
                t1 = time.time()
                res = moteur.effacer(images[mo["a"]:mo["b"], y0:y1, x0:x1], masques[mo["a"]:mo["b"], y0:y1, x0:x1])
                composition.poser_morceau(pred, res, mo, a.recouv)
                journal(f"  morceau {k + 1}/{len(morceaux)} : images {mo['a']}-{mo['b']} ({x1 - x0}x{y1 - y0}) en {time.time() - t1:.0f} s")
        moteur.liberer()
        del moteur
        ch("effacement", t)

    t = time.time()
    rng = np.random.default_rng(7)
    for i in range(n):
        if masques[i].any():
            r = composition.recoller(images[i], pred[i], masques[i])
            pred[i] = composition.grain(images[i], r, masques[i], a.grain, rng)
        else:
            pred[i] = images[i]
    ch("recollage", t)

    t = time.time()
    codec = V.ecrire(pred, sortie, info, source_audio=entree)
    ch("encodage", t)
    duree = max(0.1, n / info["fps"])
    rapport.update(secondes=ch.etapes, total=ch.total(), codec=codec, morceaux=len(morceaux),
                   minutes_par_10s_de_video=round(ch.total() / duree * 10 / 60, 2))
    return _fin(rapport, sortie, journal)


def _fin(rapport, sortie, journal):
    f = sortie.with_suffix(".rapport.json")
    json.dump(rapport, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    journal(f"  terminé en {rapport['total']} s ({rapport['total'] / 60:.1f} min) -> {sortie}")
    journal("  détail (s) : " + ", ".join(f"{k} {v}" for k, v in rapport["secondes"].items()))
    if rapport.get("licence"):
        journal(f"  licence du moteur : {rapport['licence']}")
    return rapport
