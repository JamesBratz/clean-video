"""Wan 2.2 VACE Fun A14B, deux experts GGUF Q8_0, UN EXPERT À LA FOIS (licence Apache-2.0).

Au lieu d'alterner les deux experts (18,7 Go chacun) sur chaque morceau, on travaille en passes :
  0) préparation de tous les morceaux (encodage VAE de la vidéo et des masques), aucun expert chargé ;
  1) expert « bruit fort » (structure) seul sur la carte -> ses étapes sur TOUS les morceaux, puis déchargé ;
  2) expert « bruit faible » (texture) seul sur la carte -> ses étapes sur tous les morceaux, puis décodage.
Chaque expert tient entièrement en VRAM (24 Go) : pas d'aller-retour RAM <-> carte, pic de RAM ~19 Go.
LoRA lightx2v 4 étapes (2 + 2), CFG 1, Euler (flow matching) shift 5, frontière 0,875.
"""
import gc
import time
from pathlib import Path

import numpy as np
import torch

from .vace import NEG, PROMPT, _sage_sdpa


class Vace22:
    nom = "vace2.2"
    licence = "Wan 2.2 VACE Fun A14B : Apache-2.0"
    max_f = 81
    BOUNDARY = 0.875
    DT = torch.float16  # calcul des experts en fp16 avec accumulation fp16 (2x plus rapide sur GeForce)

    def __init__(self, poids, etapes=None, sage=True, journal=print):
        from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler, WanVACEPipeline
        from transformers import AutoTokenizer, UMT5EncoderModel
        self.journal = journal
        self.poids = Path(poids)
        self.base_dir = self.poids / "wan-vace-14b"
        self.w = self.poids / "wan22-vace-fun"
        self.etapes = etapes or 4
        tok = AutoTokenizer.from_pretrained(str(self.base_dir / "tokenizer"))
        self.vae = AutoencoderKLWan.from_pretrained(str(self.base_dir / "vae"), torch_dtype=torch.bfloat16).to("cuda")
        # le texte est toujours le même : son encodage est gardé en cache (évite de charger UMT5, 11 Go)
        import hashlib
        cle = hashlib.sha1((PROMPT + "|" + NEG).encode()).hexdigest()[:12]
        cache = self.poids / f"cache_prompt_{cle}.pt"
        if cache.exists():
            self.pe = torch.load(cache).to("cuda")
        else:
            te = UMT5EncoderModel.from_pretrained(str(self.base_dir / "text_encoder"), torch_dtype=torch.bfloat16).to("cuda")
            p = WanVACEPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=self.vae,
                                scheduler=UniPCMultistepScheduler.from_pretrained(str(self.base_dir / "scheduler")))
            with torch.inference_mode():
                self.pe, _ = p.encode_prompt(prompt=PROMPT, negative_prompt=NEG, do_classifier_free_guidance=False,
                                             device=torch.device("cuda"), dtype=torch.bfloat16)
            torch.save(self.pe.cpu(), cache)
            del p, te
        gc.collect()
        torch.cuda.empty_cache()
        self.tok = tok
        self.sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
        # pipeline « outils » (sans transformeur) pour réutiliser la préparation et le décodage de diffusers
        self.outils = WanVACEPipeline(tokenizer=tok, text_encoder=None, transformer=None, vae=self.vae, scheduler=self.sch)
        # la préparation de diffusers ne lit que la config du transformeur (patch_size...) : on lui donne une config
        # légère au lieu de charger un expert
        import json
        from types import SimpleNamespace
        cfg = json.load(open(self.base_dir / "transformer" / "config.json"))
        cfg["patch_size"] = tuple(cfg["patch_size"])
        object.__setattr__(self.outils, "transformer",
                           SimpleNamespace(config=SimpleNamespace(**cfg), dtype=torch.bfloat16))
        self._sdpa = None
        if sage:
            try:
                self._sdpa = _sage_sdpa()
            except Exception:
                pass
        q = sorted((self.w / "HighNoise").glob("*.gguf"), key=lambda f: ("Q8_0" not in f.name, f.name))[0]
        self.quant = q.stem.split("-")[-1]
        journal(f"  Wan 2.2 VACE Fun A14B prêt (GGUF {self.quant}, un expert à la fois, {self.etapes} étapes, CFG 1, "
                f"attention {'SageAttention' if self._sdpa else 'PyTorch'})")

    @staticmethod
    def fichier_expert(poids, dossier):
        """Fichier GGUF d'un expert (Q8_0 en priorité)."""
        w = Path(poids) / "wan22-vace-fun" / dossier
        return sorted(w.glob("*.gguf"), key=lambda f: ("Q8_0" not in f.name, f.name))[0]

    # --- chargement d'un expert seul, avec son LoRA de vitesse ---
    def _expert(self, dossier, motif_lora):
        from diffusers import GGUFQuantizationConfig, WanVACEPipeline, WanVACETransformer3DModel
        fic = self.fichier_expert(self.poids, dossier)
        t0 = time.time()
        from ..gguf_rapide import lecture_rapide, precharger
        with lecture_rapide():  # lecture séquentielle d'un bloc, sans recopie (poids identiques)
            tr = WanVACETransformer3DModel.from_single_file(
                str(fic), config=str(self.base_dir), subfolder="transformer",
                quantization_config=GGUFQuantizationConfig(compute_dtype=self.DT), torch_dtype=self.DT)
        t1 = time.time()
        tmp = WanVACEPipeline(tokenizer=self.tok, text_encoder=None, transformer=tr, vae=self.vae, scheduler=self.sch)
        tmp.load_lora_weights(str(next(self.w.glob(motif_lora))), adapter_name="rapide")
        t2 = time.time()
        tr.to("cuda")
        torch.cuda.synchronize()
        if dossier == "HighNoise":  # l'expert texture se lit sur le disque pendant que l'expert structure calcule
            precharger(self.fichier_expert(self.poids, "LowNoise"))
        # compilation des blocs répétés : fusionne la décompression GGUF et les petites opérations (cache disque)
        tr.compile_repeated_blocks(dynamic=True)
        del tmp
        self.journal(f"      ({dossier} : lecture GGUF {t1 - t0:.1f} s, LoRA {t2 - t1:.1f} s, vers la carte {time.time() - t2:.1f} s)")
        return tr

    @torch.inference_mode()
    def effacer_lot(self, lots, graine=42):
        """lots : liste de (images uint8 BGR [L,h,w,3], masques uint8 [L,h,w]) -> liste de uint8 BGR [L,h,w,3]."""
        from PIL import Image
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev).manual_seed(graine)
        self.sch.set_timesteps(self.etapes, device=dev)
        ts, sig = self.sch.timesteps, self.sch.sigmas.to(dev)
        frontiere = self.BOUNDARY * 1000
        t0 = time.time()
        # 0) préparation de tous les morceaux
        etats = []
        for images, masques in lots:
            L = len(images)
            nf = int(np.ceil((L - 1) / 4) * 4 + 1)
            idx = list(range(L)) + [max(0, L - 2 - k) for k in range(nf - L)]
            H, W = images.shape[1:3]
            self._tuiles(H, W)
            video, masque = [], []
            for i in idx:
                im = images[i][..., ::-1].copy()
                m = masques[i] > 0
                im[m] = 127
                video.append(Image.fromarray(im))
                masque.append(Image.fromarray((m * 255).astype(np.uint8)))
            v, mk, refs = self.outils.preprocess_conditions(video, masque, None, 1, H, W, nf, torch.float32, dev)
            cond = self._latents_video(v, mk, dev)
            cond = torch.cat([cond, self.outils.prepare_masks(mk, refs, gen)], dim=1).to(self.DT)
            lat = self.outils.prepare_latents(1, 16, H, W, nf, torch.float32, dev, gen, None)
            etats.append({"L": L, "cond": cond.cpu(), "lat": lat.cpu(), "HW": (H, W)})
        torch.cuda.empty_cache()
        self.journal(f"    préparation de {len(lots)} morceaux : {time.time() - t0:.0f} s")

        def passe(tr, nom, garder):
            echelle = torch.ones(len(tr.config.vace_layers), device=dev, dtype=self.DT)
            pe = self.pe.to(self.DT)
            t1 = time.time()
            if self._sdpa:
                torch.nn.functional.scaled_dot_product_attention = self._sdpa[1]
            acc16 = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = self.DT == torch.float16
            try:
                for k, e in enumerate(etats):
                    lat, cond = e["lat"].to(dev), e["cond"].to(dev)
                    for i, t in enumerate(ts):
                        if not garder(t):
                            continue
                        v = tr(hidden_states=lat.to(self.DT), timestep=t.expand(1), encoder_hidden_states=pe,
                               control_hidden_states=cond, control_hidden_states_scale=echelle, return_dict=False)[0]
                        lat = lat + (sig[i + 1] - sig[i]) * v.float()  # pas d'Euler (flow matching)
                    e["lat"] = lat.cpu()
                    del lat, cond
                    torch.cuda.empty_cache()
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = acc16
                if self._sdpa:
                    torch.nn.functional.scaled_dot_product_attention = self._sdpa[0]
            self.journal(f"    expert {nom} : {len(etats)} morceaux en {time.time() - t1:.0f} s")

        # 1) expert structure (bruit fort), seul sur la carte
        t1 = time.time()
        hi = self._expert("HighNoise", "*high_noise*4step*.safetensors")
        self.journal(f"    chargement expert structure : {time.time() - t1:.0f} s")
        passe(hi, "structure", lambda t: t >= frontiere)
        del hi
        gc.collect()
        torch.cuda.empty_cache()
        # 2) expert texture (bruit faible), seul sur la carte
        t1 = time.time()
        lo = self._expert("LowNoise", "*low_noise*4step*.safetensors")
        self.journal(f"    chargement expert texture : {time.time() - t1:.0f} s")
        passe(lo, "texture", lambda t: t < frontiere)
        del lo
        gc.collect()
        torch.cuda.empty_cache()
        # 3) décodage
        t1 = time.time()
        moy = torch.tensor(self.vae.config.latents_mean).view(1, self.vae.config.z_dim, 1, 1, 1).to(dev)
        inv_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(dev)
        sorties = []
        for e in etats:
            self._tuiles(*e["HW"])
            lat = (e["lat"].to(dev, torch.float32) / inv_std + moy).to(self.vae.dtype)
            vid = self.vae.decode(lat, return_dict=False)[0]
            img = self.outils.video_processor.postprocess_video(vid, output_type="np")[0]
            img = (np.clip(img[:e["L"]], 0, 1) * 255).round().astype(np.uint8)
            sorties.append(np.ascontiguousarray(img[..., ::-1]))
            del lat, vid
        torch.cuda.empty_cache()
        self.journal(f"    décodage : {time.time() - t1:.0f} s")
        return sorties

    def _latents_video(self, video, mask, dev):
        """Comme WanVACEPipeline.prepare_video_latents (sans image de référence), mais les parties « gardée » et
        « à refaire » passent dans le VAE en un seul lot de 2 au lieu de deux appels."""
        vdt = self.vae.dtype
        z = self.vae.config.z_dim
        moy = torch.tensor(self.vae.config.latents_mean, device=dev, dtype=torch.float32).view(1, z, 1, 1, 1)
        inv = 1.0 / torch.tensor(self.vae.config.latents_std, device=dev, dtype=torch.float32).view(1, z, 1, 1, 1)
        video = video.to(dtype=vdt)
        m = torch.where(mask > 0.5, 1.0, 0.0).to(dtype=vdt)
        lat = self.vae.encode(torch.cat([video * (1 - m), video * m], dim=0)).latent_dist.mode()
        lat = ((lat.float() - moy) * inv).to(vdt)
        return torch.cat([lat[0:1], lat[1:2]], dim=1)

    def _tuiles(self, H, W):
        """Découpage en tuiles du VAE seulement pour les grandes zones (inutile et lent sur les petites)."""
        if H * W > 512 * 512:
            self.vae.enable_tiling()
        else:
            self.vae.disable_tiling()

    def effacer(self, images, masques, graine=42):
        return self.effacer_lot([(images, masques)], graine)[0]

    def liberer(self):
        del self.vae, self.outils
        gc.collect()
        torch.cuda.empty_cache()
