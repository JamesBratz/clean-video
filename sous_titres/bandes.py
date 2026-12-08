"""Découpe du travail en morceaux : par plan, fenêtres de <= max_f images (recouvrement court) ;
dans chaque fenêtre, une boîte serrée par groupe de bulles (bulles éloignées verticalement -> boîtes séparées),
avec une marge de contexte, alignée sur 16 px.

Plafond de taille : un morceau trop grand pour la carte (images latentes x patchs de 16x16 px > max_jetons) est
recoupé en fenêtres plus courtes. Mesuré sur la RTX 3090 avec un expert Q8 chargé (19,6 Go) : pic de 22,1 Go à
11 500 jetons, 23,1 Go à 16 800 ; au-delà, Windows déborde en mémoire partagée et le calcul devient très lent."""
import numpy as np

MAX_JETONS = 13000


def jetons(L, hauteur, largeur):
    """Longueur de la séquence vue par le transformeur pour L images de hauteur x largeur px."""
    nf = int(np.ceil((L - 1) / 4) * 4 + 1)
    return ((nf - 1) // 4 + 1) * (hauteur // 16) * (largeur // 16)


def _fenetres(lon, max_f, recouv):
    """Fenêtres (début, fin) de longueur égale (4k+1, <= max_f) couvrant `lon` images, recouvrement `recouv`."""
    if lon <= max_f:
        return [(0, lon)]
    nb = int(np.ceil((lon - recouv) / (max_f - recouv)))
    L = int(np.ceil((lon + (nb - 1) * recouv) / nb))
    L = min(max_f, int(np.ceil((L - 1) / 4) * 4 + 1))
    return [(int(round(d)), int(round(d)) + L) for d in np.linspace(0, lon - L, nb)]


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


def decouper(masques, plans, max_f=81, recouv=8, marge=48, pas_temporel=4, max_jetons=MAX_JETONS):
    n, h, w = masques.shape
    lignes = masques.max(axis=2) > 0  # [N, H]
    l_min = int(np.ceil((recouv + 1) / 4) * 4 + 1)  # une fenêtre doit dépasser le recouvrement
    morceaux = []
    for k, (a, b) in enumerate(plans):
        lon = b - a
        if not lignes[a:b].any():
            continue
        for d, f in _fenetres(lon, max_f, recouv):
            s, e = a + d, a + f
            for gy0, gy1 in _groupes(lignes[s:e].any(axis=0), ecart=3 * marge):
                zone = masques[s:e, gy0:gy1]
                xs = np.where(zone.max(axis=(0, 1)) > 0)[0]
                y0, y1 = _aligner(max(0, gy0 - marge), min(h, gy1 + marge), h)
                x0, x1 = _aligner(max(0, xs.min() - marge), min(w, xs.max() + 1 + marge), w)
                sous = [(0, e - s)]
                if max_jetons and jetons(e - s, y1 - y0, x1 - x0) > max_jetons:  # trop grand pour la carte
                    t_max = max(1, max_jetons // max(1, ((y1 - y0) // 16) * ((x1 - x0) // 16)))
                    sous = _fenetres(e - s, max(l_min, (t_max - 1) * 4 + 1), recouv)
                for j, (d2, f2) in enumerate(sous):
                    morceaux.append({"plan": k, "a": s + d2, "b": s + f2, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                                     "suite": d > 0 or j > 0, "fin_plan": s + f2 == b, "pas": pas_temporel})
    return morceaux
