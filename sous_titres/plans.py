"""Découpage en plans (coupes franches et jump cuts) sur les images en mémoire.

Différence image à image sur des vignettes 96x? (luminance + histogramme de teinte) ; une coupe est
retenue quand le score dépasse à la fois un seuil absolu et plusieurs fois la médiane locale.
"""
import cv2
import numpy as np


def detecter(images, min_plan=8):
    n = len(images)
    if n < 2:
        return [(0, n)]
    h, w = images.shape[1:3]
    vw = 96
    vh = max(16, int(round(h * vw / w)))
    vign = np.stack([cv2.resize(im, (vw, vh), interpolation=cv2.INTER_AREA) for im in images]).astype(np.float32)
    lum = vign.mean(axis=3)
    d_pix = np.abs(np.diff(lum, axis=0)).mean(axis=(1, 2))
    hsv = np.stack([cv2.cvtColor(v.astype(np.uint8), cv2.COLOR_BGR2HSV) for v in vign])
    hist = np.stack([np.histogram(x[..., 0], bins=24, range=(0, 180))[0] for x in hsv]).astype(np.float32)
    hist /= hist.sum(axis=1, keepdims=True) + 1e-6
    d_hist = 0.5 * np.abs(np.diff(hist, axis=0)).sum(axis=1)
    score = d_pix / 255.0 * 4 + d_hist
    coupes = []
    for t in range(len(score)):
        loc = np.concatenate([score[max(0, t - 12):t], score[t + 1:t + 13]])
        med = np.median(loc) if len(loc) else 0
        if score[t] > 0.12 and score[t] > 3.0 * med + 0.03:
            if not coupes or (t + 1) - coupes[-1] >= min_plan:
                coupes.append(t + 1)
    bornes = [0] + coupes + [n]
    return [(a, b) for a, b in zip(bornes[:-1], bornes[1:]) if b > a]
