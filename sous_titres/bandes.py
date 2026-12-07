"""Découpe du travail en morceaux : par plan, fenêtres de <= max_f images (recouvrement court) ;
dans chaque fenêtre, une boîte serrée par groupe de bulles (bulles éloignées verticalement -> boîtes séparées),
avec une marge de contexte, alignée sur 16 px."""
import numpy as np


def _aligner(a, b, taille_max, align=16, mini=128):
    lon = max(mini, int(np.ceil((b - a) / align) * align))
    lon = min(lon, taille_max - taille_max % align)
    centre = (a + b) / 2
    a2 = int(round(centre - lon / 2))
    a2 = max(0, min(taille_max - lon, a2))
    return a2, a2 + lon


def _groupes(lignes_actives, ecart):
    """Regroupe les lignes masquées en bandes verticales séparées d'au moins `ecart` pixels."""
    ys = np.where(lignes_actives)[0]
    if not len(ys):
        return []
    grp, debut, prec = [], ys[0], ys[0]
    for y in ys[1:]:
        if y - prec > ecart:
            grp.append((debut, prec + 1))
            debut = y
        prec = y
    grp.append((debut, prec + 1))
    return grp


def decouper(masques, plans, max_f=81, recouv=8, marge=48, pas_temporel=4):
    n, h, w = masques.shape
    lignes = masques.max(axis=2) > 0  # [N, H]
    morceaux = []
    for k, (a, b) in enumerate(plans):
        lon = b - a
        if not lignes[a:b].any():
            continue
        if lon <= max_f:
            fen = [(0, lon)]
        else:  # morceaux de longueur égale (4k+1), recouvrement minimal `recouv`
            nb = int(np.ceil((lon - recouv) / (max_f - recouv)))
            L = int(np.ceil((lon + (nb - 1) * recouv) / nb))
            L = min(max_f, int(np.ceil((L - 1) / 4) * 4 + 1))
            fen = [(int(round(d)), int(round(d)) + L) for d in np.linspace(0, lon - L, nb)]
        for d, f in fen:
            s, e = a + d, a + f
            for gy0, gy1 in _groupes(lignes[s:e].any(axis=0), ecart=3 * marge):
                zone = masques[s:e, gy0:gy1]
                xs = np.where(zone.max(axis=(0, 1)) > 0)[0]
                y0, y1 = _aligner(max(0, gy0 - marge), min(h, gy1 + marge), h)
                x0, x1 = _aligner(max(0, xs.min() - marge), min(w, xs.max() + 1 + marge), w)
                morceaux.append({"plan": k, "a": s, "b": e, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                                 "suite": d > 0, "fin_plan": e == b, "pas": pas_temporel})
    return morceaux
