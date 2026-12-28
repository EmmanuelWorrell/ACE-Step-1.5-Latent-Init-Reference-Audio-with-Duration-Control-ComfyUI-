"""
Latent Arranger v2 (reference strength)  -  single-file ComfyUI custom node

Sits between the audio VAE encode and the samplers. It weakens the reference arrangement that is baked into the
encoded latent by mixing it with fresh noise, so the sampler has to invent more of the music itself.

  reference_strength = 1.0  -> latent passes through unchanged (full reference arrangement)
  reference_strength = 0.0  -> pure noise with the same per-channel statistics (no reference arrangement at all)

The noise is matched to each latent channel's mean/std and the mix keeps the variance constant, so the result still
looks like a "normal" latent to the sampler. The voice timbre is NOT in this path: with the core ReferenceTimbreAudio
setup it comes from the separate timbre latent.

Second output "suggested_denoise": a denoise that rises as strength falls (the sampler needs more room to repair
extra noise). Wire it to a sampler's denoise if you want one master dial; otherwise ignore it.

Install: put this file in ComfyUI/custom_nodes/ and restart ComfyUI. Bypass the node (Ctrl+B) to switch it off.
"""
import math
import random as _random

import torch


class LatentArrangerV2:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "reference_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "1 = keep the reference arrangement, 0 = replace it with noise (fully original)."}),
            "block_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                                        "tooltip": "0 = apply to the whole song evenly (one consistent result). "
                                                   ">0 = only some blocks of this length are changed (patchy)."}),
            "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                 "tooltip": "only used when block_seconds > 0: fraction of blocks that get changed"}),
            "frames_per_second": ("INT", {"default": 25, "min": 1, "max": 200,
                                          "tooltip": "latent frames per second (ACE-Step 1.5 = 25); only used for block_seconds"}),
            "denoise_at_full_strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01,
                                                   "tooltip": "the denoise you use when reference_strength = 1; the suggested_denoise output rises toward 1.0 as strength falls"}),
        }}

    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("latent", "suggested_denoise")
    FUNCTION = "apply"
    CATEGORY = "latent/audio"
    DESCRIPTION = "Weakens the reference arrangement in an audio latent by mixing in matched noise (reference_strength)."

    def apply(self, latent, seed, reference_strength=0.5, block_seconds=0.0, amount=1.0,
              frames_per_second=25, denoise_at_full_strength=0.55):
        a = float(reference_strength)
        suggested = float(denoise_at_full_strength) + (1.0 - float(denoise_at_full_strength)) * (1.0 - a)
        s = latent["samples"]
        if a >= 0.999 or s.dim() != 3:
            if s.dim() != 3:
                print("[LatentArrangerV2] unexpected latent shape %s - passing through" % (tuple(s.shape),))
            else:
                print("[LatentArrangerV2] reference_strength %.2f = unchanged" % a)
            return (latent, suggested)
        b = math.sqrt(max(0.0, 1.0 - a * a))
        sf = s.float()
        mean = sf.mean(dim=-1, keepdim=True)
        std = sf.std(dim=-1, keepdim=True) + 1e-6
        z = (sf - mean) / std
        g = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        n = torch.randn(tuple(z.shape), generator=g).to(z.dtype).to(z.device)
        full = (mean + std * (z * a + n * b)).to(s.dtype)

        T = s.shape[-1]
        if block_seconds and block_seconds > 0 and amount < 1.0:
            blk = max(1, int(round(block_seconds * frames_per_second)))
            nb = max(1, T // blk)
            k = max(1, int(round(amount * nb)))
            chosen = sorted(_random.Random(int(seed)).sample(range(nb), min(nb, k)))
            out = s.clone()
            for i in chosen:
                lo = i * blk
                hi = T if i == nb - 1 else lo + blk
                out[..., lo:hi] = full[..., lo:hi]
            where = "%d of %d blocks of %.1fs" % (len(chosen), nb, block_seconds)
        else:
            out = full
            where = "the whole song"
        print("[LatentArrangerV2] reference_strength %.2f (noise share %.2f) on %s | suggested denoise %.2f"
              % (a, b, where, suggested))
        res = dict(latent)
        res["samples"] = out
        return (res, suggested)


NODE_CLASS_MAPPINGS = {"LatentArrangerV2": LatentArrangerV2}
NODE_DISPLAY_NAME_MAPPINGS = {"LatentArrangerV2": "Latent Arranger v2 (reference strength)"}
print("[LatentArrangerV2] loaded")
