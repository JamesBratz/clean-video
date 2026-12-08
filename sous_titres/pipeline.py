"""Orchestration : lecture -> plans -> masques -> effacement Wan VACE par morceaux -> recollage dans le masque
(+ grain optionnel) -> encodage avec l'audio d'origine. Tout reste en mémoire, aucun fichier intermédiaire.

Mode lot (plusieurs vidéos ou un dossier) : chaque vidéo est lue, masquée et préparée (encodage VAE de ses
morceaux, puis ses images sont libérées) ; les deux experts passent ensuite UNE fois chacun sur les morceaux de
toutes les vidéos du groupe ; enfin chaque vidéo est décodée, relue, recollée et encodée. Le moteur, la
compilation et les experts ne sont chargés qu'une fois par groupe. Un groupe réunit autant de vidéos que le
budget de RAM des morceaux préparés le permet (--lot-go)."""
import gc
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from . import bandes, composition, masques as M, plans as P, video as V

OUTIL = Path(__file__).resolve().parents[1]
POIDS = OUTIL / "weights"
EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
SUFFIXES_SORTIE = ("_sans-sous-titres", "_masque")  # fichiers produits par l'outil : ignorés dans un dossier


class Chrono:
    def __init__(self):
        self.t0 = time.time()
        self.etapes = {}

    def __call__(self, nom, debut):
        self.etapes[nom] = round(time.time() - debut, 1)

    def ajouter(self, nom, secondes):
        self.etapes[nom] = round(self.etapes.get(nom, 0) + secondes, 1)

    def total(self):
        return round(time.time() - self.t0, 1)


def lister(entrees, sortie=None, mask_only=False, journal=print):
    """Vidéos à traiter -> liste de (entrée, sortie).
    Un dossier donne ses vidéos (non récursif, sans les fichiers déjà produits par l'outil). Avec une seule vidéo,
    -o est le fichier de sortie ; avec plusieurs, -o est un dossier (créé au besoin) ; sans -o, chaque sortie est
    écrite à côté de sa source."""
    if isinstance(entrees, (str, Path)):
        entrees = [entrees]
    fichiers, dossier_donne = [], False
    for e in entrees:
        p = Path(e)
        if p.is_dir():
            dossier_donne = True
            for f in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                if not (f.is_file() and f.suffix.lower() in EXTENSIONS):
                    continue
                if f.stem.endswith(SUFFIXES_SORTIE):
                    journal(f"  ignorée (déjà une sortie de l'outil) : {f.name}")
                    continue
                fichiers.append(f)
        elif p.is_file():
            fichiers.append(p)
        else:
            raise SystemExit(f"introuvable : {e}")
    vus, uniques = set(), []
    for f in fichiers:
        cle = str(f.resolve()).lower()
        if cle not in vus:
            vus.add(cle)
            uniques.append(f)
    suffixe = "_masque.mp4" if mask_only else "_sans-sous-titres.mp4"
    if sortie and len(uniques) == 1 and not dossier_donne and not Path(sortie).is_dir():
        return [(uniques[0], Path(sortie))]
    dossier = Path(sortie) if sortie else None
    if dossier is not None:
        if dossier.suffix.lower() in EXTENSIONS:
            raise SystemExit("avec plusieurs vidéos, -o doit être un dossier")
        dossier.mkdir(parents=True, exist_ok=True)
    paires = [(f, (dossier or f.parent) / (f.stem + suffixe)) for f in uniques]
    cibles = [str(s.resolve()).lower() for _, s in paires]
    if len(set(cibles)) != len(cibles):
        raise SystemExit("deux vidéos donneraient le même fichier de sortie : renommer l'une d'elles ou retirer -o")
    return paires


def executer(a, journal=print):
    """Point d'entrée : une vidéo, plusieurs vidéos ou des dossiers. Renvoie la liste des rapports."""
    videos = lister(a.entree, a.sortie, a.mask_only, journal)
    if getattr(a, "reprendre", False):
        restantes = []
        for e, s in videos:
            if s.exists():
                journal(f"  déjà faite (sortie présente), passée : {e.name}")
            else:
                restantes.append((e, s))
        videos = restantes
    if not videos:
        journal("  aucune vidéo à traiter")
        return []
    if a.use_mask and len(videos) > 1:
        raise SystemExit("--use-mask ne s'utilise qu'avec une seule vidéo")
    if a.mask_only:
        rapports = []
        for k, (e, s) in enumerate(videos):
            if len(videos) > 1:
                journal(f"[{k + 1}/{len(videos)}] {e.name}")
            rapports.append(_masque_seul(e, s, a, journal))
        return rapports
    return _lot(videos, a, journal)


# --- utilitaires ---

def _moteur(a, journal):
    if a.modele == "2.2":
        if not any((POIDS / "wan22-vace-fun" / "HighNoise").glob("*.gguf")):
            raise SystemExit("Wan 2.2 VACE Fun n'est pas installé : lancer install.ps1 -Avec22")
        from .moteurs.vace22 import Vace22
        return Vace22(POIDS, etapes=a.etapes, sage=not a.no_sage, journal=journal)
    from .moteurs.vace21 import Vace21
    if Vace21.fichier(POIDS) is None:
        raise SystemExit("Wan 2.1 VACE n'est pas installé : lancer install.ps1 (install.ps1 -Amd sur une carte AMD)")
    if os.environ.get("CV21_ANCIEN") == "1":  # banc : ancien moteur morceau par morceau (référence)
        from .moteurs.vace import Vace
        return Vace(POIDS, etapes=a.etapes, sage=not a.no_sage, version="2.1", journal=journal)
    lora = getattr(a, "lora", None)
    if lora and not (POIDS / Vace21.LORAS[lora]["fichier"]).exists():
        raise SystemExit(f"LoRA {lora} absente de {POIDS} : lancer install.ps1 -AvecLightx2v")
    return Vace21(POIDS, etapes=a.etapes, sage=not a.no_sage, lora=lora, journal=journal)


def _demarrer_imports():
    """Import de diffusers (~7 s) en arrière-plan pendant la lecture et les masques."""
    def _importer():
        import diffusers  # noqa: F401
        from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,  # noqa: F401
                               GGUFQuantizationConfig, WanVACEPipeline, WanVACETransformer3DModel)
    threading.Thread(target=_importer, daemon=True).start()


def _precharger_structure():
    """Lecture disque de l'expert structure en arrière-plan (consommée au chargement de l'expert)."""
    from .gguf_rapide import precharger
    from .moteurs.vace22 import Vace22
    try:
        precharger(Vace22.fichier_expert(POIDS, "HighNoise"))
    except IndexError:
        pass


def _lire_et_masquer(entree, sortie, a, journal, ch, rapport, avec_plans=True):
    t = time.time()
    info = V.sonder(entree)
    images = V.lire(entree, info)
    n = len(images)
    ch("lecture", t)
    journal(f"  vidéo : {info['largeur']}x{info['hauteur']}, {n} images, {info['fps']:.2f} i/s ({info['duree']:.1f} s)")
    plans = None
    if avec_plans:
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
    return info, images, plans, masques


def _masque_seul(entree, sortie, a, journal):
    ch = Chrono()
    rapport = {"entree": str(entree), "sortie": str(sortie), "moteur": "masque seul"}
    info, images, _, masques = _lire_et_masquer(entree, sortie, a, journal, ch, rapport, avec_plans=False)
    t = time.time()
    V.ecrire(M.apercu(images, masques), sortie, info, source_audio=entree)
    ch("encodage", t)
    rapport.update(secondes=ch.etapes, total=ch.total())
    return _fin(rapport, sortie, journal)


# --- effacement : une vidéo = un lot d'une vidéo ---

def _lot(videos, a, journal):
    t_lot = time.time()
    seul = len(videos) == 1
    _demarrer_imports()
    if a.modele == "2.2":
        if seul:  # l'expert structure se lit pendant la lecture et les masques
            _precharger_structure()
    elif seul and os.environ.get("CV21_ANCIEN") != "1":
        from .moteurs.vace21 import Vace21
        Vace21.precharger(POIDS)  # le modèle se lit pendant la lecture et les masques (profil NVIDIA seulement)
    budget = a.lot_go * 1e9
    m = {"moteur": None}  # créé à la première vidéo qui a des sous-titres, gardé pour tout le lot
    rapports, groupe, taille = [], [], 0
    for k, (entree, sortie) in enumerate(videos):
        dernier = k == len(videos) - 1
        if not seul:  # pas de lecture anticipée de l'expert en lot : avec une longue vidéo en préparation,
            # ses 18,7 Go verrouillés s'ajouteraient aux images et aux masques en RAM (gain : ~10 s par groupe)
            journal(f"[{k + 1}/{len(videos)}] {entree.name}")
        try:
            tr = _preparer(entree, sortie, a, journal, m, garder=seul, debut=t_lot if seul else None)
        except Exception as ex:  # une vidéo illisible n'arrête pas le lot
            journal(f"  ÉCHEC de la préparation : {ex}")
            rapports.append({"entree": str(entree), "sortie": str(sortie), "erreur": str(ex)})
            _vider_carte()
            continue
        tr["lot"] = {"videos": len(videos), "position": k + 1}
        groupe.append(tr)
        taille += tr["octets"]
        if dernier or taille >= budget:
            rapports += _terminer(groupe, m["moteur"], a, journal)
            groupe, taille = [], 0
    if groupe:  # la dernière vidéo a échoué : finir celles déjà préparées
        rapports += _terminer(groupe, m["moteur"], a, journal)
    if m["moteur"] is not None:
        m["moteur"].liberer()
    if not seul:
        _resume(rapports, time.time() - t_lot, journal)
    return rapports


def _max_jetons(a):
    """Plafond de taille d'un morceau : option --max-jetons, sinon selon la carte (13 000 sur 24 Go, 7 000 en
    dessous ; Wan 2.2 : 13 000, ses réglages ne sont validés que sur 24 Go)."""
    if getattr(a, "max_jetons", None):
        return a.max_jetons
    if a.modele == "2.2":
        return bandes.MAX_JETONS
    from . import materiel
    return materiel.max_jetons()


def _vider_carte():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _preparer(entree, sortie, a, journal, m, garder, debut=None):
    """Lecture, plans, masques, découpe et encodage VAE des morceaux. Sans `garder`, les images sont libérées
    (relues à la fin) et le masque est gardé compressé : la RAM ne grossit que des morceaux préparés."""
    ch = Chrono()
    if debut:  # vidéo seule : le temps total part du lancement, comme avant le mode lot
        ch.t0 = debut
    rapport = {"entree": str(entree), "sortie": str(sortie), "moteur": f"Wan {a.modele} VACE"}
    info, images, plans, masques = _lire_et_masquer(entree, sortie, a, journal, ch, rapport)
    if not masques.any():
        journal("  aucun sous-titre détecté : copie de la vidéo sans modification")
    morceaux = bandes.decouper(masques, plans, max_f=81, recouv=a.recouv, marge=a.marge, max_jetons=_max_jetons(a))
    tr = {"entree": entree, "sortie": sortie, "info": info, "n": len(images), "rapport": rapport, "ch": ch,
          "morceaux": morceaux, "etats": None, "lots": None, "octets": 0, "seul": garder}
    if morceaux:
        if m["moteur"] is None:
            t = time.time()
            m["moteur"] = _moteur(a, journal)
            ch("chargement", t)
        moteur = m["moteur"]
        lots = [(images[mo["a"]:mo["b"], mo["y0"]:mo["y1"], mo["x0"]:mo["x1"]],
                 masques[mo["a"]:mo["b"], mo["y0"]:mo["y1"], mo["x0"]:mo["x1"]]) for mo in morceaux]
        t = time.time()
        if hasattr(moteur, "preparer"):
            tr["etats"] = moteur.preparer(lots)
            tr["octets"] = sum(e["cond"].nbytes + e["lat"].nbytes for e in tr["etats"])
        elif garder:  # ancien moteur (Wan 2.1) : effacement morceau par morceau à la fin
            tr["lots"] = lots
        else:
            raise RuntimeError("le mode lot demande le moteur Wan 2.2")
        ch.ajouter("effacement", time.time() - t)
        del lots
    if garder:
        tr["images"], tr["masques"] = images, masques
    else:
        tr["images"], tr["masques"] = None, (np.packbits(masques > 0, axis=-1), masques.shape)
    return tr


def _terminer(groupe, moteur, a, journal):
    """Les experts passent une fois sur les morceaux de tout le groupe, puis chaque vidéo est finie."""
    etats = [e for tr in groupe for e in (tr["etats"] or [])]
    if etats:
        M.liberer_ocr()  # la carte ne garde que l'expert en cours
        gc.collect()
        if len(groupe) > 1:
            journal(f"  experts sur {len(etats)} morceaux de {len(groupe)} vidéos")
        t = time.time()
        moteur.debruiter(etats)
        duree = time.time() - t
        # chaque vidéo reçoit le temps de calcul de ses morceaux + sa part des chargements (au prorata)
        calcul = sum(e["t"] for e in etats) or 1.0
        for tr in groupe:
            propre = sum(e["t"] for e in (tr["etats"] or []))
            tr["ch"].ajouter("effacement", propre + (duree - calcul) * propre / calcul)
    rapports = []
    for tr in groupe:
        try:
            rapports.append(_finir(tr, moteur, a, journal))
        except Exception as ex:
            journal(f"  ÉCHEC de la finition de {tr['entree'].name} : {ex}")
            rapports.append({"entree": str(tr["entree"]), "sortie": str(tr["sortie"]), "erreur": str(ex)})
        tr.clear()  # libère la RAM de cette vidéo avant la suivante
    return rapports


def _finir(tr, moteur, a, journal):
    """Décodage des morceaux, recollage dans le masque, encodage avec l'audio d'origine."""
    ch, rapport, info, n = tr["ch"], tr["rapport"], tr["info"], tr["n"]
    entree, sortie, morceaux = tr["entree"], tr["sortie"], tr["morceaux"]
    if not tr["seul"]:
        journal(f"  fin de {entree.name}")
    sorties = []
    if morceaux:
        rapport["licence"] = moteur.licence
        t = time.time()
        if tr["etats"] is not None:
            sorties = moteur.decoder(tr["etats"])
        else:
            for k, (im, m) in enumerate(tr["lots"]):
                t1 = time.time()
                sorties.append(moteur.effacer(im, m))
                journal(f"  morceau {k + 1}/{len(tr['lots'])} en {time.time() - t1:.0f} s")
        ch.ajouter("effacement", time.time() - t)
    images = tr["images"]
    if images is None:
        t = time.time()
        images = V.lire(entree, info)
        ch("relecture", t)
        if len(images) != n:
            raise RuntimeError(f"relecture : {len(images)} images au lieu de {n}")
    masques = tr["masques"]
    if isinstance(masques, tuple):
        bits, forme = masques
        masques = (np.unpackbits(bits, axis=-1)[..., :forme[2]] * 255).astype(np.uint8)
    pred = images.copy()
    for mo, res in zip(morceaux, sorties):
        composition.poser_morceau(pred, res, mo, a.recouv)
    del sorties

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
    # une vidéo seule : temps réel ; en lot : somme de ses étapes + sa part des étapes communes
    total = ch.total() if tr["seul"] else round(sum(ch.etapes.values()), 1)
    duree = max(0.1, n / info["fps"])
    rapport.update(secondes=ch.etapes, total=total, codec=codec, morceaux=len(morceaux),
                   minutes_par_10s_de_video=round(total / duree * 10 / 60, 2))
    if not tr["seul"]:
        rapport["lot"] = tr["lot"]
    return _fin(rapport, sortie, journal)


def _resume(rapports, duree, journal):
    journal("")
    journal(f"lot terminé : {len(rapports)} vidéo(s) en {duree:.0f} s ({duree / 60:.1f} min)")
    for r in rapports:
        nom = Path(r["entree"]).name
        if "erreur" in r:
            journal(f"  ÉCHEC  {nom} : {r['erreur']}")
        else:
            journal(f"  {r['total']:7.1f} s  ({r['minutes_par_10s_de_video']:.2f} min par 10 s)  {nom}")


def _fin(rapport, sortie, journal):
    f = sortie.with_suffix(".rapport.json")
    json.dump(rapport, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    journal(f"  terminé en {rapport['total']} s ({rapport['total'] / 60:.1f} min) -> {sortie}")
    journal("  détail (s) : " + ", ".join(f"{k} {v}" for k, v in rapport["secondes"].items()))
    if rapport.get("licence"):
        journal(f"  licence du moteur : {rapport['licence']}")
    return rapport
