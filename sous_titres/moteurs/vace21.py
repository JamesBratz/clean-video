"""Wan 2.1 VACE 14B en GGUF (Q8_0 sur une carte de 24 Go, Q4_K_M sur 16 Go), LoRA CausVid v1.5 (force 0,3),
6 étapes UniPC (flow shift 5), CFG 1. Les réglages dépendent du profil de la carte (NVIDIA ou AMD, voir
materiel.py) ; le profil NVIDIA reprend exactement les réglages validés sur le banc.
Licences : Wan 2.1 VACE Apache-2.0, LoRA CausVid CC BY-NC 4.0 (non commercial, voir `licence`).
C'est le moteur de l'essai « H » (08_H_outil_vace21), préféré par l'utilisateur : la 2.2 invente des lettres
fantômes et aplatit certains tissus sur la vidéo 08.

Même organisation que vace22, pour partager le mode lot du pipeline :
  0) preparer : encodage VAE des morceaux (aucun modèle sur la carte) ;
  1) debruiter : le modèle seul sur la carte (18,7 Go), ses 6 étapes sur TOUS les morceaux donnés ;
  2) decoder : décodage VAE des morceaux d'une vidéo.
Chaque morceau a son propre générateur (graine 42) : le résultat ne dépend pas des autres morceaux ni des autres
vidéos du lot (comme l'ancien moteur morceau par morceau).

Réglages de vitesse : profil de la carte (materiel.reglages_wan21). Pour le banc, la variable d'environnement CV21
peut les remplacer, par exemple CV21="dt=bf16,vae=fp32,compile=0,rapide=0,tuiles=toujours" ; autres clés :
acc16, sage, blocs (0/1), rapide (1 = tampon, memmap, 0), quant (ex. Q4_K_M), lora.
"""
import gc
import os
import time
from pathlib import Path

import numpy as np
import torch

from .vace import NEG, PROMPT, _sage_sdpa, _sdpa_blocs

_DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class Vace21:
    nom = "vace2.1"
    max_f = 81
    PREFIXE = "Wan2.1_14B_VACE-"  # + quantification + ".gguf" (QuantStack/Wan2.1_14B_VACE-GGUF)
    # LoRA de vitesse (licences vérifiées sur Hugging Face le 08/12/2026). Wan 2.1 VACE lui-même est sous Apache-2.0.
    #  - causvid : extraite par Kijai de CausVid / lightx2v Wan2.1-T2V-14B-CausVid -> CC BY-NC 4.0, NON commercial.
    #    Réglage de l'essai « H » : force 0,3, 6 étapes UniPC (flow shift 5).
    #  - lightx2v : LoRA officielle lightx2v/Wan2.1-Distill-Loras (distillation DMD2 4 étapes, sans CFG) -> Apache-2.0.
    #    Réglage officiel (LightX2V configs/distill/wan21/wan_t2v_distill_lora_4step_cfg.json) : force 1,
    #    pas 1000/750/500/250 décalés (shift 5), Euler.
    LORAS = {
        "causvid": {"fichier": "Wan21_CausVid_14B_T2V_lora_rank32_v1_5_no_first_block.safetensors", "force": 0.3,
                    "etapes": 6, "planif": "unipc", "licence": "CC BY-NC 4.0 (usage non commercial)"},
        "lightx2v": {"fichier": "wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors", "force": 1.0,
                     "etapes": 4, "planif": "distill", "licence": "Apache-2.0"},
    }
    LORA = "causvid"
    # Profil NVIDIA, validé sur le banc le 08/12/2026 (extrait de 10 s, garde-fou qualité réussi à chaque étape,
    # 40,5 dB d'écart dans les zones effacées face à l'ancien moteur = visuellement identique) :
    #   ancien moteur (bf16, VAE fp32, tuiles toujours) 339 s -> VAE bf16 + tuiles auto 264 s -> lecture rapide 250 s
    #   -> calcul fp16 208 s -> compilation des blocs 172,5 s (cache chaud ; ~200 s à la toute première exécution).
    # Pour revenir aux valeurs de l'ancien moteur : CV21="dt=bf16,vae=fp32,tuiles=toujours,compile=0,rapide=0".
    # Profil AMD (non testé sur ce PC) : voir materiel.py.

    def __init__(self, poids, etapes=None, sage=True, lora=None, journal=print):
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
        self._options()
        if lora:
            self.LORA = lora
        self.journal = journal
        self.poids = Path(poids)
        self.base_dir = self.poids / "wan-vace-14b"
        self.lora = self.LORAS[self.LORA]
        self.etapes = etapes or self.lora["etapes"]
        self.licence = f"Wan 2.1 VACE 14B : Apache-2.0 ; LoRA {self.LORA} : {self.lora['licence']}"
        self.vae = AutoencoderKLWan.from_pretrained(str(self.base_dir / "vae"), torch_dtype=self.VAE_DT).to("cuda")
        self.pe = self._texte()
        gc.collect()
        torch.cuda.empty_cache()
        self.sch = UniPCMultistepScheduler.from_pretrained(str(self.base_dir / "scheduler"), flow_shift=5.0)
        # pipeline « outils » (sans transformeur) : préparation et décodage de diffusers, avec une config légère
        self.outils = WanVACEPipeline(tokenizer=None, text_encoder=None, transformer=None, vae=self.vae, scheduler=self.sch)
        import json
        from types import SimpleNamespace
        cfg = json.load(open(self.base_dir / "transformer" / "config.json"))
        cfg["patch_size"] = tuple(cfg["patch_size"])
        object.__setattr__(self.outils, "transformer", SimpleNamespace(config=SimpleNamespace(**cfg), dtype=self.DT))
        self.n_vace = len(cfg["vace_layers"])
        self._sdpa, attention = None, "PyTorch"
        if sage and self.SAGE:
            try:
                self._sdpa, attention = _sage_sdpa(), "SageAttention"
            except Exception:
                pass
        if self._sdpa is None and self.BLOCS:  # pas de noyau fusionné (AMD RDNA2) : attention par blocs de requêtes
            self._sdpa, attention = _sdpa_blocs(), "PyTorch par blocs"
        self.tr = None
        fic = self.fichier(self.poids)
        quant = fic.stem.split("-")[-1] if fic else "?"
        dt = {v: k for k, v in _DT.items()}
        journal(f"  Wan 2.1 VACE 14B prêt (profil {self.PROFIL}, GGUF {quant}, LoRA {self.LORA} {self.lora['force']}, "
                f"{self.etapes} étapes, CFG 1, calcul {dt[self.DT]}, VAE {dt[self.VAE_DT]}, attention {attention}, "
                f"compilation {'oui' if self.COMPILE else 'non'})")

    @classmethod
    def reglages(cls):
        """Réglages effectifs : profil de la carte (materiel.py), remplacés par la variable d'environnement CV21."""
        from .. import materiel
        r = dict(materiel.reglages_wan21())
        r["DT"], r["VAE_DT"] = _DT[r["DT"]], _DT[r["VAE_DT"]]
        r["LORA"], r["QUANT"] = cls.LORA, materiel.quantifications()
        for item in filter(None, os.environ.get("CV21", "").split(",")):
            k, v = item.split("=")
            if k == "dt":
                r["DT"] = _DT[v]
            elif k == "vae":
                r["VAE_DT"] = _DT[v]
            elif k == "tuiles":
                r["TUILES"] = v
            elif k == "compile":
                r["COMPILE"] = v == "1"
            elif k == "rapide":  # 1 = tampon verrouillé, memmap = fichier mappé sans copie, 0 = lecture de diffusers
                r["RAPIDE"] = {"1": "tampon", "0": False}.get(v, v)
            elif k in ("acc16", "sage", "blocs"):
                r[k.upper()] = v == "1"
            elif k == "quant":
                r["QUANT"] = [v]
            elif k == "lora":
                r["LORA"] = v
        return r

    @classmethod
    def precharger(cls, poids):
        """Lecture du modèle en arrière-plan (pendant la lecture et les masques), si le tampon verrouillé est actif."""
        fic = cls.fichier(poids)
        if fic and cls.reglages()["RAPIDE"] == "tampon":
            from ..gguf_rapide import precharger
            precharger(fic)

    def _options(self):
        for k, v in self.reglages().items():
            setattr(self, k, v)

    def _texte(self):
        """Encodage du texte, gardé en cache (même texte que la 2.2 : évite de charger UMT5, 11 Go)."""
        import hashlib
        cle = hashlib.sha1((PROMPT + "|" + NEG).encode()).hexdigest()[:12]
        cache = self.poids / f"cache_prompt_{cle}.pt"
        if cache.exists():
            return torch.load(cache).to("cuda")
        from diffusers import UniPCMultistepScheduler, WanVACEPipeline
        from transformers import AutoTokenizer, UMT5EncoderModel
        tok = AutoTokenizer.from_pretrained(str(self.base_dir / "tokenizer"))
        try:  # chargé directement sur la carte, morceau par morceau : peu de RAM (11 Go de poids)
            te = UMT5EncoderModel.from_pretrained(str(self.base_dir / "text_encoder"), torch_dtype=torch.bfloat16,
                                                  device_map="cuda")
        except Exception:
            te = UMT5EncoderModel.from_pretrained(str(self.base_dir / "text_encoder"),
                                                  torch_dtype=torch.bfloat16).to("cuda")
        p = WanVACEPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=self.vae,
                            scheduler=UniPCMultistepScheduler.from_pretrained(str(self.base_dir / "scheduler")))
        with torch.inference_mode():
            pe, _ = p.encode_prompt(prompt=PROMPT, negative_prompt=NEG, do_classifier_free_guidance=False,
                                    device=torch.device("cuda"), dtype=torch.bfloat16)
        torch.save(pe.cpu(), cache)
        del p, te
        return pe

    @classmethod
    def fichier(cls, poids):
        """Fichier GGUF du modèle : la première quantification présente dans l'ordre du profil (None si aucune)."""
        for q in cls.reglages()["QUANT"]:
            f = Path(poids) / f"{cls.PREFIXE}{q}.gguf"
            if f.exists():
                return f
        return None

    # --- modèle ---
    def _charger(self):
        from diffusers import GGUFQuantizationConfig, WanVACEPipeline, WanVACETransformer3DModel
        t0 = time.time()
        args = dict(config=str(self.base_dir), subfolder="transformer",
                    quantization_config=GGUFQuantizationConfig(compute_dtype=self.DT), torch_dtype=self.DT)
        fic = str(self.fichier(self.poids))
        if self.RAPIDE in (True, "tampon", "memmap"):
            from ..gguf_rapide import lecture_rapide
            # tampon : lecture séquentielle dans un tampon verrouillé ; memmap : vues sur le fichier mappé, peu de RAM
            with lecture_rapide(tampon=self.RAPIDE != "memmap"):  # dans les deux cas, poids identiques, sans recopie
                tr = WanVACETransformer3DModel.from_single_file(fic, **args)
        else:
            tr = WanVACETransformer3DModel.from_single_file(fic, **args)
        t1 = time.time()
        tmp = WanVACEPipeline(tokenizer=None, text_encoder=None, transformer=tr, vae=self.vae, scheduler=self.sch)
        tmp.load_lora_weights(str(self.poids / self.lora["fichier"]), adapter_name="rapide")
        tmp.set_adapters(["rapide"], [self.lora["force"]])
        t2 = time.time()
        tr.to("cuda")
        torch.cuda.synchronize()
        del tmp
        if self.COMPILE:
            tr.compile_repeated_blocks(dynamic=True)
        self.journal(f"      (modèle : lecture GGUF {t1 - t0:.1f} s, LoRA {t2 - t1:.1f} s, vers la carte {time.time() - t2:.1f} s)")
        return tr

    def effacer_lot(self, lots, graine=42):
        etats = self.preparer(lots, graine)
        self.debruiter(etats)
        return self.decoder(etats)

    @torch.inference_mode()
    def preparer(self, lots, graine=42):
        """0) Encodage VAE des morceaux d'une vidéo (le modèle n'est pas sur la carte)."""
        from PIL import Image
        dev = torch.device("cuda")
        t0 = time.time()
        etats = []
        for images, masques in lots:
            gen = torch.Generator(device=dev).manual_seed(graine)  # une graine par morceau (comme l'ancien moteur)
            L = len(images)
            nf = int(np.ceil((L - 1) / 4) * 4 + 1)
            idx = list(range(L)) + [max(0, L - 2 - k) for k in range(nf - L)]
            H, W = images.shape[1:3]
            self._tuiles(H, W)
            video, masque = [], []
            for i in idx:
                im = images[i][..., ::-1].copy()
                m = masques[i] > 0
                im[m] = 127  # zone à reconstruire en gris neutre
                video.append(Image.fromarray(im))
                masque.append(Image.fromarray((m * 255).astype(np.uint8)))
            v, mk, refs = self.outils.preprocess_conditions(video, masque, None, 1, H, W, nf, torch.float32, dev)
            cond = self.outils.prepare_video_latents(v, mk, refs, gen, dev)
            cond = torch.cat([cond, self.outils.prepare_masks(mk, refs, gen)], dim=1).to(self.DT)
            lat = self.outils.prepare_latents(1, 16, H, W, nf, torch.float32, dev, gen, None)
            etats.append({"L": L, "cond": cond.cpu(), "lat": lat.cpu(), "HW": (H, W), "t": 0.0})
        torch.cuda.empty_cache()
        self.journal(f"    préparation de {len(lots)} morceaux : {time.time() - t0:.0f} s")
        return etats

    @torch.inference_mode()
    def debruiter(self, etats):
        """1) Le modèle seul sur la carte, ses étapes sur tous les morceaux donnés. e["t"] = temps de calcul."""
        dev = torch.device("cuda")
        t1 = time.time()
        if self.tr is None:
            self.tr = self._charger()
        self.journal(f"    chargement du modèle : {time.time() - t1:.0f} s")
        tr = self.tr
        echelle = torch.ones(self.n_vace, device=dev, dtype=self.DT)
        pe = self.pe.to(self.DT)
        t1 = time.time()
        if self._sdpa:
            torch.nn.functional.scaled_dot_product_attention = self._sdpa[1]
        acc16 = None
        if self.ACC16:  # accumulation fp16 des produits matriciels (GeForce) ; laissée telle quelle sur AMD
            try:
                acc16 = torch.backends.cuda.matmul.allow_fp16_accumulation
                torch.backends.cuda.matmul.allow_fp16_accumulation = self.DT == torch.float16
            except Exception:
                acc16 = None
        try:
            if self.lora["planif"] == "distill":  # pas officiels de la distillation (comme LightX2V), Euler
                s = torch.tensor([1 - k / self.etapes for k in range(self.etapes)], dtype=torch.float64)
                s = 5.0 * s / (1 + 4.0 * s)  # décalage (shift) 5
                sig = torch.cat([s, torch.zeros(1, dtype=torch.float64)]).float().to(dev)
            for e in etats:
                t2 = time.time()
                lat, cond = e["lat"].to(dev), e["cond"].to(dev)
                if self.lora["planif"] == "distill":
                    for i in range(self.etapes):
                        v = tr(hidden_states=lat.to(self.DT), timestep=(sig[i] * 1000).expand(1), encoder_hidden_states=pe,
                               control_hidden_states=cond, control_hidden_states_scale=echelle, return_dict=False)[0]
                        lat = lat + (sig[i + 1] - sig[i]) * v.float()
                else:
                    self.sch.set_timesteps(self.etapes, device=dev)  # remet à zéro l'historique d'UniPC
                    for t in self.sch.timesteps:
                        v = tr(hidden_states=lat.to(self.DT), timestep=t.expand(1), encoder_hidden_states=pe,
                               control_hidden_states=cond, control_hidden_states_scale=echelle, return_dict=False)[0]
                        lat = self.sch.step(v, t, lat, return_dict=False)[0]
                e["lat"], e["cond"] = lat.cpu(), None
                del lat, cond, v
                torch.cuda.empty_cache()
                e["t"] += time.time() - t2
        finally:
            if acc16 is not None:
                torch.backends.cuda.matmul.allow_fp16_accumulation = acc16
            if self._sdpa:
                torch.nn.functional.scaled_dot_product_attention = self._sdpa[0]
        self.journal(f"    modèle : {len(etats)} morceaux en {time.time() - t1:.0f} s")
        self._liberer_modele()

    def _liberer_modele(self):
        """Le modèle quitte la carte après chaque groupe : le décodage et la vidéo suivante ont la place."""
        self.tr = None
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def decoder(self, etats):
        """2) Décodage VAE des morceaux d'une vidéo -> liste de uint8 BGR [L,h,w,3]."""
        dev = torch.device("cuda")
        t1 = time.time()
        moy = torch.tensor(self.vae.config.latents_mean).view(1, self.vae.config.z_dim, 1, 1, 1).to(dev)
        inv_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(dev)
        sorties = []
        for e in etats:
            self._tuiles(*e["HW"])
            lat = (e["lat"].to(dev, torch.float32) / inv_std + moy).to(self.vae.dtype)
            e["lat"] = None
            vid = self.vae.decode(lat, return_dict=False)[0]
            img = self.outils.video_processor.postprocess_video(vid, output_type="np")[0]
            img = (np.clip(img[:e["L"]], 0, 1) * 255).round().astype(np.uint8)
            sorties.append(np.ascontiguousarray(img[..., ::-1]))
            del lat, vid
        torch.cuda.empty_cache()
        self.journal(f"    décodage : {time.time() - t1:.0f} s")
        return sorties

    def _tuiles(self, H, W):
        if self.TUILES == "toujours" or H * W > 512 * 512:
            self.vae.enable_tiling()
        else:
            self.vae.disable_tiling()

    def effacer(self, images, masques, graine=42):
        return self.effacer_lot([(images, masques)], graine)[0]

    def liberer(self):
        self.tr = None
        del self.vae, self.outils
        gc.collect()
        torch.cuda.empty_cache()
