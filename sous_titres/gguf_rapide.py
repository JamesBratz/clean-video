"""Chargement rapide des fichiers GGUF dans diffusers.

diffusers lit le GGUF via np.memmap (lecture page par page, ~1 Go/s) puis recopie chaque tenseur
(19,6 s sur 22 pour un expert de 18,7 Go). Ici : lecture séquentielle du fichier en gros blocs dans un seul
tampon (vitesse du NVMe), et les tenseurs sont des vues de ce tampon (pas de copie ; pic de RAM = taille du fichier).
Les poids obtenus sont identiques octet pour octet.

Préchargement : la lecture disque peut tourner en arrière-plan (fil séparé) pendant que la carte calcule.
"""
import contextlib
import os
import threading

import numpy as np
import torch

_PRECHARGES = {}


def _lire_fichier(chemin, bloc=256 << 20):
    taille = os.path.getsize(chemin)
    try:  # mémoire verrouillée : transfert vers la carte ~4x plus rapide (DMA)
        tampon = torch.empty(taille, dtype=torch.uint8, pin_memory=True).numpy()
    except Exception:
        tampon = np.empty(taille, np.uint8)
    vue = memoryview(tampon)
    with open(chemin, "rb", buffering=0) as f:
        pos = 0
        while pos < taille:
            n = f.readinto(vue[pos:pos + bloc])
            if not n:
                break
            pos += n
    return tampon


class _Prechargement:
    def __init__(self, chemin):
        self.tampon = None
        self.fil = threading.Thread(target=self._lire, args=(chemin,), daemon=True)
        self.fil.start()

    def _lire(self, chemin):
        self.tampon = _lire_fichier(chemin)

    def obtenir(self):
        self.fil.join()
        t, self.tampon = self.tampon, None
        return t


def precharger(chemin):
    """Lance la lecture du fichier en arrière-plan (sans effet s'il est déjà en cours)."""
    cle = os.path.abspath(str(chemin))
    if cle not in _PRECHARGES:
        _PRECHARGES[cle] = _Prechargement(cle)


def _tampon(chemin):
    p = _PRECHARGES.pop(os.path.abspath(str(chemin)), None)
    return p.obtenir() if p else _lire_fichier(chemin)


def _charger_gguf(chemin, return_tensors=False):
    import gguf
    from gguf import GGUFReader
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES, GGUFParameter
    memmap = np.memmap
    np.memmap = lambda path, mode="r", *a, **k: _tampon(path)
    try:
        lecteur = GGUFReader(chemin)
    finally:
        np.memmap = memmap
    params = {}
    for t in lecteur.tensors:
        q = t.tensor_type
        quantifie = q not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
        if quantifie and q not in SUPPORTED_GGUF_QUANT_TYPES:
            raise ValueError(f"{t.name} : type de quantification GGUF non pris en charge ({q})")
        w = torch.from_numpy(t.data)  # vue sur le tampon, sans copie
        params[t.name] = GGUFParameter(w, quant_type=q) if quantifie else w
    return params


@contextlib.contextmanager
def lecture_rapide():
    from diffusers.models import model_loading_utils as mlu
    origine = mlu.load_gguf_checkpoint
    mlu.load_gguf_checkpoint = _charger_gguf
    try:
        yield
    finally:
        mlu.load_gguf_checkpoint = origine
