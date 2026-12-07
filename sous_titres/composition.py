"""Recollage dans le masque (bord adouci), fondu entre morceaux, réinjection de grain."""
import cv2
import numpy as np

K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))


def boite(m, marge=24):
    ys, xs = np.where(m.max(axis=1) > 0)[0], np.where(m.max(axis=0) > 0)[0]
    if not len(ys):
        return None
    h, w = m.shape
    return max(0, ys.min() - marge), min(h, ys.max() + 1 + marge), max(0, xs.min() - marge), min(w, xs.max() + 1 + marge)


def alpha(m):
    m01 = (m > 0).astype(np.float32)
    flou = cv2.GaussianBlur(cv2.dilate(m, K7).astype(np.float32) / 255.0, (0, 0), 1.5)
    return np.maximum(m01, flou)


def poser_morceau(pred, sortie, mo, recouv):
    """Écrit la sortie d'un morceau dans pred (images complètes), avec fondu sur les images de recouvrement."""
    y0, y1, x0, x1 = mo["y0"], mo["y1"], mo["x0"], mo["x1"]
    L = mo["b"] - mo["a"]
    for j in range(L):
        i = mo["a"] + j
        if mo["suite"] and j < recouv:
            r = (j + 1) / (recouv + 1)
            zone = pred[i, y0:y1, x0:x1].astype(np.float32)
            pred[i, y0:y1, x0:x1] = (zone * (1 - r) + sortie[j].astype(np.float32) * r).round().astype(np.uint8)
        else:
            pred[i, y0:y1, x0:x1] = sortie[j]


def grain(orig, rempli, m, force, rng):
    """Ajoute dans le masque le grain fin qui manque par rapport à l'anneau autour de chaque bulle."""
    if force <= 0 or not m.any():
        return rempli
    b = boite(m, marge=30)
    y0, y1, x0, x1 = b
    o = orig[y0:y1, x0:x1].astype(np.float32)
    p = rempli[y0:y1, x0:x1].astype(np.float32)
    mm = m[y0:y1, x0:x1]
    ho, hp = o - cv2.GaussianBlur(o, (0, 0), 1.2), p - cv2.GaussianBlur(p, (0, 0), 1.2)
    bruit = cv2.GaussianBlur(rng.standard_normal(p.shape).astype(np.float32), (0, 0), 0.6)
    bruit /= bruit.reshape(-1, 3).std(axis=0) + 1e-6
    ajout = np.zeros_like(p)
    nlab, lab = cv2.connectedComponents((mm > 0).astype(np.uint8))
    for k in range(1, nlab):
        comp = (lab == k).astype(np.uint8)
        dedans = cv2.erode(comp, K9) > 0
        anneau = (cv2.dilate(comp, K41) > 0) & ~(cv2.dilate(comp, K9) > 0)
        if dedans.sum() < 50 or anneau.sum() < 50:
            continue
        manque = np.sqrt(np.clip(ho[anneau].std(axis=0) ** 2 - hp[dedans].std(axis=0) ** 2, 0, None)) * force
        ajout[comp > 0] = bruit[comp > 0] * manque
    out = rempli.copy()
    out[y0:y1, x0:x1] = np.clip(p + ajout * alpha(mm)[..., None], 0, 255).round().astype(np.uint8)
    return out


def recoller(orig, pred, m):
    """Résultat = original hors masque, prédiction dans le masque (bord adouci sur ~4 px)."""
    if not m.any():
        return orig.copy()
    y0, y1, x0, x1 = boite(m)
    out = orig.copy()
    a = alpha(m[y0:y1, x0:x1])[..., None]
    out[y0:y1, x0:x1] = (orig[y0:y1, x0:x1].astype(np.float32) * (1 - a) + pred[y0:y1, x0:x1].astype(np.float32) * a).round().astype(np.uint8)
    return out
