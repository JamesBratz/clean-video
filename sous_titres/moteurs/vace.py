"""Moteur d'effacement Wan VACE via diffusers (sans ComfyUI). Licence Apache-2.0.

  version 2.1 : Wan 2.1 VACE 14B, GGUF Q8, LoRA CausVid (6 étapes, CFG 1), UniPC shift 5.
  version 2.2 : Wan 2.2 VACE Fun A14B (deux experts : bruit fort -> structure, bruit faible -> texture), GGUF Q6_K,
                LoRA lightx2v 4 étapes (2 + 2, CFG 1), Euler shift 5, frontière 0,875.
Le texte (prompt) est encodé une seule fois puis l'encodeur UMT5 (11 Go) est libéré.
"""
from pathlib import Path

import numpy as np
import torch

PROMPT = ("A natural, realistic video of the same scene, clean image without any text, subtitles, captions or "
          "white boxes, consistent clothing, skin and background.")
NEG = ("字幕, subtitles, captions, text, letters, words, watermark, logo, white box, blurry, low quality, JPEG "
       "artifacts, deformed hands, extra fingers, static, overexposed")


def _sage_sdpa():
    from sageattention import sageattn
    orig = torch.nn.functional.scaled_dot_product_attention

    @torch.compiler.disable  # l'attention reste hors du graphe compilé (noyaux Triton de SageAttention)
    def sage(query, key, value, is_causal):
        return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal)

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
        if (attn_mask is None and dropout_p == 0 and scale is None and not enable_gqa
                and query.dtype in (torch.float16, torch.bfloat16) and query.shape[-1] in (64, 128)
                and query.shape[-2] >= 1024 and key.shape[-2] == query.shape[-2]):
            return sage(query, key, value, is_causal)
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                    scale=scale, enable_gqa=enable_gqa, **kw)
    return orig, sdpa


def _sdpa_blocs(budget=512 << 20):
    """Attention calculée par blocs de requêtes (profil AMD).

    Sans noyau d'attention fusionné (cartes AMD RDNA2 sous Windows : pas de flash/mem-efficient attention), PyTorch
    matérialise la matrice d'attention entière, têtes x jetons x jetons (plusieurs Go pour un morceau) : la carte
    déborde. Ici les requêtes passent par blocs, chaque bloc voyant toutes les clés : le résultat est le même
    (softmax ligne par ligne) et la mémoire transitoire reste sous `budget` octets."""
    orig = torch.nn.functional.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
        L, S = query.shape[-2], key.shape[-2]
        n = max(1, query.numel() // max(1, L * query.shape[-1]))  # lots x têtes
        bloc = max(64, budget // max(1, n * S * 8))  # scores fp32 + probabilités fp32
        if attn_mask is not None or is_causal or dropout_p or L <= bloc:
            return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                        scale=scale, enable_gqa=enable_gqa, **kw)
        return torch.cat([orig(query[..., i:i + bloc, :], key, value, scale=scale, enable_gqa=enable_gqa, **kw)
                          for i in range(0, L, bloc)], dim=-2)
    return orig, sdpa


class Vace:
    nom = "vace"
    max_f = 81

    def __init__(self, poids, etapes=None, sage=True, version="2.1", journal=print):
        from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, GGUFQuantizationConfig,
                               UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel)
        from transformers import AutoTokenizer, UMT5EncoderModel
        poids = Path(poids)
        base = poids / "wan-vace-14b"
        self.version = version
        self.licence = f"Wan {version} VACE : Apache-2.0"
        tok = AutoTokenizer.from_pretrained(str(base / "tokenizer"))
        te = UMT5EncoderModel.from_pretrained(str(base / "text_encoder"), torch_dtype=torch.bfloat16).to("cuda")
        vae = AutoencoderKLWan.from_pretrained(str(base / "vae"), torch_dtype=torch.float32)
        vae.enable_tiling()  # évite le pic de mémoire à l'encodage/décodage des grandes zones
        pipe_txt = WanVACEPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=vae,
                                   scheduler=UniPCMultistepScheduler.from_pretrained(str(base / "scheduler")))
        with torch.inference_mode():
            self.pe, self.npe = pipe_txt.encode_prompt(prompt=PROMPT, negative_prompt=NEG, do_classifier_free_guidance=True,
                                                       device=torch.device("cuda"), dtype=torch.bfloat16)
        del pipe_txt, te
        torch.cuda.empty_cache()
        q = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)

        def charger(fic):
            return WanVACETransformer3DModel.from_single_file(str(fic), config=str(base), subfolder="transformer",
                                                              quantization_config=q, torch_dtype=torch.bfloat16)
        if version == "2.2":
            w = poids / "wan22-vace-fun"

            def meilleur(dossier):  # Q8_0 en priorité
                fic = sorted((w / dossier).glob("*.gguf"), key=lambda p: ("Q8_0" not in p.name, p.name))
                return fic[0]
            fic_hi, fic_lo = meilleur("HighNoise"), meilleur("LowNoise")
            hi, lo = charger(fic_hi), charger(fic_lo)
            quant = fic_hi.stem.split("-")[-1]
            sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
            self.pipe = WanVACEPipeline(tokenizer=tok, text_encoder=None, transformer=hi, transformer_2=lo, vae=vae,
                                        scheduler=sch, boundary_ratio=0.875)
            self.pipe.load_lora_weights(str(next(w.glob("*high_noise*4step*.safetensors"))), adapter_name="rapide_hi")
            self.pipe.load_lora_weights(str(next(w.glob("*low_noise*4step*.safetensors"))), adapter_name="rapide_lo",
                                        load_into_transformer_2=True)
            self.etapes, self.cfg = etapes or 4, 1.0
            self.pipe.enable_model_cpu_offload()  # un expert à la fois sur la carte
            descr = f"Wan 2.2 VACE Fun A14B (2 experts GGUF {quant}, {self.etapes} étapes, CFG 1)"
        else:
            tr = charger(poids / "Wan2.1_14B_VACE-Q8_0.gguf")
            sch = UniPCMultistepScheduler.from_pretrained(str(base / "scheduler"), flow_shift=5.0)
            self.pipe = WanVACEPipeline(tokenizer=tok, text_encoder=None, transformer=tr, vae=vae, scheduler=sch)
            self.pipe.load_lora_weights(str(poids / "Wan21_CausVid_14B_T2V_lora_rank32_v1_5_no_first_block.safetensors"),
                                        adapter_name="causvid")
            self.pipe.set_adapters(["causvid"], [0.3])
            self.etapes, self.cfg = etapes or 6, 1.0
            self.pipe.to("cuda")
            descr = f"Wan 2.1 VACE 14B (GGUF Q8, {self.etapes} étapes, CFG 1)"
        self.pipe.set_progress_bar_config(disable=True)
        self._sdpa = None
        if sage:
            try:
                self._sdpa = _sage_sdpa()
            except Exception:
                pass
        journal(f"  {descr} chargé, attention {'SageAttention' if self._sdpa else 'PyTorch'}")

    @torch.inference_mode()
    def effacer(self, images, masques, graine=42):
        """images uint8 BGR [L,h,w,3], masques uint8 [L,h,w] -> uint8 BGR ; L <= 81, h et w multiples de 16."""
        from PIL import Image
        L = len(images)
        nf = int(np.ceil((L - 1) / 4) * 4 + 1)
        idx = list(range(L)) + [max(0, L - 2 - k) for k in range(nf - L)]
        H, W = images.shape[1:3]
        video, masque = [], []
        for i in idx:
            im = images[i][..., ::-1].copy()
            m = masques[i] > 0
            im[m] = 127  # zone à reconstruire en gris neutre
            video.append(Image.fromarray(im))
            masque.append(Image.fromarray((m * 255).astype(np.uint8)))
        kw = dict(prompt_embeds=self.pe)
        if self.version == "2.2":
            kw["guidance_scale_2"] = self.cfg
        if self._sdpa:
            torch.nn.functional.scaled_dot_product_attention = self._sdpa[1]
        try:
            out = self.pipe(video=video, mask=masque, height=H, width=W, num_frames=nf, num_inference_steps=self.etapes,
                            guidance_scale=self.cfg, generator=torch.Generator(device="cuda").manual_seed(graine),
                            output_type="np", **kw).frames[0]
        finally:
            if self._sdpa:
                torch.nn.functional.scaled_dot_product_attention = self._sdpa[0]
            torch.cuda.empty_cache()  # évite l'accumulation d'un morceau à l'autre (débordement en mémoire partagée)
        out = (np.clip(out[:L], 0, 1) * 255).round().astype(np.uint8)
        return np.ascontiguousarray(out[..., ::-1])

    def liberer(self):
        del self.pipe
        torch.cuda.empty_cache()
