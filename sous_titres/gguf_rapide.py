"""Chargement rapide des fichiers GGUF dans diffusers.

diffusers lit le GGUF via np.memmap (lecture page par page, ~1 Go/s) puis recopie chaque tenseur
(19,6 s sur 22 pour un expert de 18,7 Go). Ici : lecture séquentielle du fichier en gros blocs dans un seul
tampon (vitesse du NVMe), et les tenseurs sont des vues de ce tampon (pas de copie ; pic de RAM = taille du fichier).
Les poids obtenus sont identiques octet pour octet.

Préchargement : la lecture disque peut tourner en arrière-plan (fil séparé) pendant que la carte calcule.

Mémoire verrouillée (transfert DMA vers la carte, ~2x plus rapide) : le tampon est verrouillé à sa taille exacte
par cudaHostRegister. torch.empty(pin_memory=True) arrondit à la puissance de 2 supérieure : un expert de 18,7 Go
verrouillait 32 Gio sur 47,5 Go de RAM, et deux tampons à la fois saturaient la machine.
"""
import contextlib
import gc
import os
import threading
import weakref

import numpy as np
import torch

_PRECHARGES = {}
_DERNIER = None  # dernier tampon remis à diffusers : sert à vérifier qu'il a bien été rendu


def _verrouiller(tampon):
    """Verrouille un tampon numpy en mémoire, à sa taille exacte ; déverrouillé automatiquement à sa libération.
    Fait dans un fil à part : un échec ne laisse pas d'erreur CUDA en attente dans le fil appelant."""
    res = {}

    def _faire():
        try:
            cudart = torch.cuda.cudart()
            ptr = tampon.ctypes.data
            res["ok"] = int(cudart.cudaHostRegister(ptr, tampon.nbytes, 0)) == 0
            if res["ok"]:
                weakref.finalize(tampon, cudart.cudaHostUnregister, ptr)
        except Exception:
            res["ok"] = False

    fil = threading.Thread(target=_faire)
    fil.start()
    fil.join()
    return res.get("ok", False)


def _lire_fichier(chemin, bloc=256 << 20):
    taille = os.path.getsize(chemin)
    tampon = np.empty(taille, np.uint8)
    vue = memoryview(tampon)
    with open(chemin, "rb", buffering=0) as f:
        pos = 0
        while pos < taille:
            n = f.readinto(vue[pos:pos + bloc])
            if not n:
                break
            pos += n
    _verrouiller(tampon)  # après la lecture : les pages sont déjà en mémoire, le verrouillage est rapide
    return tampon


def tampon_libere():
    """Vrai si le dernier tampon d'expert a été rendu (plus aucune vue dessus)."""
    gc.collect()
    return _DERNIER is None or _DERNIER() is None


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
    global _DERNIER
    p = _PRECHARGES.pop(os.path.abspath(str(chemin)), None)
    t = p.obtenir() if p else _lire_fichier(chemin)
    _DERNIER = weakref.ref(t)
    return t


def _charger_gguf(chemin, return_tensors=False, tampon=True):
    """tampon=True : fichier lu d'un bloc dans un tampon verrouillé (rapide, pic de RAM = taille du fichier).
    tampon=False : tenseurs = vues sur le fichier mappé (np.memmap), sans copie : très peu de RAM (profil AMD 16 Go)."""
    import warnings

    import gguf
    from gguf import GGUFReader
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES, GGUFParameter
    if tampon:
        memmap = np.memmap
        np.memmap = lambda path, mode="r", *a, **k: _tampon(path)
        try:
            lecteur = GGUFReader(chemin)
        finally:
            np.memmap = memmap
    else:
        lecteur = GGUFReader(chemin)
    params = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # vues en lecture seule : rien ne les modifie avant la carte
        for t in lecteur.tensors:
            q = t.tensor_type
            quantifie = q not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
            if quantifie and q not in SUPPORTED_GGUF_QUANT_TYPES:
                raise ValueError(f"{t.name} : type de quantification GGUF non pris en charge ({q})")
            w = torch.from_numpy(t.data)  # vue sur le tampon ou sur le fichier mappé, sans copie
            params[t.name] = GGUFParameter(w, quant_type=q) if quantifie else w
    return params


def _charger_gguf_mappe(chemin, return_tensors=False):
    return _charger_gguf(chemin, return_tensors, tampon=False)


@contextlib.contextmanager
def lecture_rapide(tampon=True):
    from diffusers.models import model_loading_utils as mlu
    origine = mlu.load_gguf_checkpoint
    mlu.load_gguf_checkpoint = _charger_gguf if tampon else _charger_gguf_mappe
    try:
        yield
    finally:
        mlu.load_gguf_checkpoint = origine
