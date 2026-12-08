"""Masques des sous-titres incrustés, image par image.

Détection de texte RapidOCR (PP-OCR, détection seule ; GPU via PyTorch si possible), puis tri :
  - bulle  : texte sur fond blanc (sous-titres TikTok/Reels) -> on masque toute la bulle blanche
  - contour: gros texte clair à contour/ombre sombre (sous-titres classiques) -> boîte du texte élargie
  - clair  : texte blanc fin sans bulle ni contour net (accroches, légendes en police fine) -> boîte élargie
  Sans bulle, la boîte est élargie d'une hauteur de ligne sur les côtés (emoji de fin de ligne) et n'est gardée
  que si elle reste immobile sur plusieurs images analysées (un texte incrusté ne bouge pas, une main si).
  - le reste (texte de la scène : étiquettes, collier, écran...) est ignoré
Puis union temporelle (apparitions/disparitions, ratés ponctuels) et dilatation.
"""
import time

import cv2
import numpy as np

SEUIL_BLANC = 222
HAUTEUR_LIGNE_MAX = 0.15  # hauteur maximale d'une ligne de texte détectée, en fraction de la hauteur de l'image
_OCR = None  # moteur de détection gardé d'une vidéo à l'autre (mode lot)


def _moteur_ocr(gpu=True):
    global _OCR
    if _OCR is None:
        _OCR = _creer_ocr(gpu)
    return _OCR


def liberer_ocr():
    """Rend la place sur la carte avant les experts (le moteur est recréé à la vidéo suivante si besoin)."""
    global _OCR
    _OCR = None


def _creer_ocr(gpu=True):
    from rapidocr import RapidOCR
    base = {"Global.use_cls": False, "Global.use_rec": False, "Global.log_level": "error"}
    if gpu:
        try:
            from rapidocr import EngineType
            ocr = RapidOCR(params={**base, "Det.engine_type": EngineType.TORCH, "EngineConfig.torch.use_cuda": True})
            ocr(np.zeros((64, 64, 3), np.uint8), use_det=True, use_cls=False, use_rec=False)
            return ocr, "gpu"
        except Exception:
            pass
    return RapidOCR(params=base), "cpu"


def _elargir(r, dx, dy, w, h):
    return max(0, r[0] - dx), max(0, r[1] - dy), min(w, r[2] + dx), min(h, r[3] + dy)


def _classer(img, poly, style):
    """Renvoie (type, rect) ou None."""
    h, w = img.shape[:2]
    p = np.asarray(poly)
    r = (max(0, int(p[:, 0].min())), max(0, int(p[:, 1].min())), min(w, int(p[:, 0].max())), min(h, int(p[:, 1].max())))
    if r[2] - r[0] < 6 or r[3] - r[1] < 5:
        return None
    if r[3] - r[1] > HAUTEUR_LIGNE_MAX * h:
        return None  # une ligne de texte n'est jamais si haute : fausse détection (zone texturée, transition)
    zone = img[r[1]:r[3], r[0]:r[2]]
    mn, mx = zone.min(axis=2), zone.max(axis=2)
    fw, fd = (mn > SEUIL_BLANC).mean(), (mx < 70).mean()
    # anneau autour de la boîte, calculé localement
    e = _elargir(r, 8, 6, w, h)
    loc = img[e[1]:e[3], e[0]:e[2]].min(axis=2) > SEUIL_BLANC
    interieur = np.zeros(loc.shape, bool)
    i0 = _elargir(r, 2, 1, w, h)
    interieur[i0[1] - e[1]:i0[3] - e[1], i0[0] - e[0]:i0[2] - e[0]] = True
    anneau = ~interieur
    f_anneau = loc[anneau].mean() if anneau.any() else 0.0
    if style in ("auto", "bulle") and (f_anneau >= 0.55 or (fw > 0.4 and fw + fd > 0.75)):
        return "bulle", _bulle(img, r)
    if style in ("auto", "texte"):
        haut = r[3] - r[1]
        hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
        clair = (mn > 190) | ((hsv[..., 2] > 200) & (hsv[..., 1] > 90))  # blanc ou jaune vif
        sombre = mx < 60
        # sans bulle, la boîte est élargie d'une hauteur de ligne de chaque côté : l'OCR laisse souvent dehors
        # l'emoji de fin de ligne (💛...), qui resterait seul à l'écran
        if haut >= 0.018 * h and 0.10 <= clair.mean() <= 0.65 and sombre.mean() >= 0.05:
            return "contour", _elargir(r, max(6, haut), 5, w, h)
        # texte blanc sans bulle ni contour net (accroches en police fine, ombre légère) : traits blanc pur sur un
        # fond qui ne l'est pas, ligne large
        gris = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
        if (haut >= 0.018 * h and r[2] - r[0] >= 3 * haut and 0.05 <= fw <= 0.35 and f_anneau < 0.3
                and np.percentile(gris, 95) >= 245 and np.median(gris) <= 215):
            return "clair", _elargir(r, max(8, haut), 6, w, h)
    return None


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _immobiles(libres, pas, voisins=6, mini=3):
    """Textes sans bulle : une boîte n'est gardée que si une boîte au même endroit (IoU >= 0,5, quelle que soit sa
    catégorie) existe sur au moins `mini` des images analysées voisines. Un texte incrusté est immobile ; une
    fausse détection dans la scène (main, bras, tissu, reflet) bouge ou ne dure pas."""
    gardes = {}
    for i, trs in libres.items():
        for t, r in trs:
            n = sum(any(_iou(r, q) >= 0.5 for _, q in libres.get(i + d * pas, ()))
                    for d in range(-voisins, voisins + 1) if d)
            if n >= mini:
                gardes.setdefault(i, []).append((t, r))
    return gardes


def _bulle(img, r):
    h, w = img.shape[:2]
    win = _elargir(r, 80, 30, w, h)
    blanc = (img[win[1]:win[3], win[0]:win[2]].min(axis=2) > SEUIL_BLANC).astype(np.uint8)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(blanc, connectivity=8)
    ext, inn = _elargir(r, 8, 6, w, h), _elargir(r, 2, 1, w, h)
    anneau = np.zeros(blanc.shape, bool)
    anneau[ext[1] - win[1]:ext[3] - win[1], ext[0] - win[0]:ext[2] - win[0]] = True
    anneau[inn[1] - win[1]:inn[3] - win[1], inn[0] - win[0]:inn[2] - win[0]] = False
    touches = np.bincount(lab[anneau].ravel(), minlength=nlab)
    bx0, by0, bx1, by1 = r
    for k in range(1, nlab):
        if touches[k] < 10:
            continue  # composante blanche qui ne borde pas le texte
        sx, sy, sw, sh, _ = stats[k]
        cx0, cy0, cx1, cy1 = sx + win[0], sy + win[1], sx + sw + win[0], sy + sh + win[1]
        if cx0 <= win[0] and win[0] > 0:
            cx0 = r[0] - 12
        if cx1 >= win[2] and win[2] < w:
            cx1 = r[2] + 12
        if cy0 <= win[1] and win[1] > 0:
            cy0 = r[1] - 10
        if cy1 >= win[3] and win[3] < h:
            cy1 = r[3] + 10
        bx0, by0, bx1, by1 = min(bx0, cx0), min(by0, cy0), max(bx1, cx1), max(by1, cy1)
    return max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)


def calculer(images, style="auto", dilatation=4, zone=None, pas=None, journal=print):
    """Renvoie (masques uint8 [N,H,W] 0/255, infos)."""
    t0 = time.time()
    n, h, w = images.shape[:3]
    ocr, dev = _moteur_ocr()
    pas = pas or 2  # une image sur deux ; l'union temporelle couvre l'image sautée
    rects = [[] for _ in range(n)]
    types = {"bulle": 0, "contour": 0, "clair": 0}
    libres = {}  # textes sans bulle, gardés seulement s'ils restent immobiles
    y_min, y_max = (0, h) if not zone else (int(zone[0] / 100 * h), int(zone[1] / 100 * h))
    for i in range(0, n, pas):
        img = images[i]
        res = ocr(img, use_det=True, use_cls=False, use_rec=False)
        for poly in ([] if res.boxes is None else res.boxes):
            c = _classer(img, poly, style)
            if c is None:
                continue
            t, r = c
            cy = (r[1] + r[3]) / 2
            if not (y_min <= cy <= y_max):
                continue
            if t != "bulle":
                libres.setdefault(i, []).append((t, r))
                continue
            types[t] += 1
            rects[i].append(r)
    for i, trs in _immobiles(libres, pas).items():
        for t, r in trs:
            types[t] += 1
            rects[i].append(r)
    masques = np.zeros((n, h, w), np.uint8)
    for i in range(n):
        for x0, y0, x1, y1 in rects[i]:
            masques[i, y0:y1, x0:x1] = 255
    # union temporelle : couvre les images non analysées (pas) + 1 image de marge
    rayon = pas
    union = masques.copy()
    for d in range(1, rayon + 1):
        union[d:] = np.maximum(union[d:], masques[:-d])
        union[:-d] = np.maximum(union[:-d], masques[d:])
    if dilatation > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatation + 1, 2 * dilatation + 1))
        for i in range(n):
            if union[i].any():
                union[i] = cv2.dilate(union[i], k)
    infos = {"ocr": dev, "pas": pas, "images_masquees": int((union.reshape(n, -1).max(axis=1) > 0).sum()),
             "detections": types, "secondes": round(time.time() - t0, 1)}
    journal(f"  masques : {infos['images_masquees']}/{n} images avec sous-titres (bulles {types['bulle']}, "
            f"texte à contour {types['contour']}, texte clair {types['clair']}, OCR {dev}) en {infos['secondes']} s")
    return union, infos


def sauver(masques, chemin):
    np.savez_compressed(chemin, bits=np.packbits(masques > 0, axis=-1), forme=np.array(masques.shape))


def charger(chemin):
    d = np.load(chemin)
    n, h, w = d["forme"]
    return (np.unpackbits(d["bits"], axis=-1)[..., :w] * 255).astype(np.uint8)


def apercu(images, masques):
    """Images avec le masque en rouge, pour vérifier la détection."""
    out = images.copy()
    m = masques > 0
    out[m] = (out[m] * 0.45 + np.array([0, 0, 255]) * 0.55).astype(np.uint8)
    return out
