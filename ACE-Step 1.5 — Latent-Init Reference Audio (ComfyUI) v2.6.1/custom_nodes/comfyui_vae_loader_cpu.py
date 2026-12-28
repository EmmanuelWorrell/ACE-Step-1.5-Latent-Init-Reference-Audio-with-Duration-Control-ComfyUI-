"""
ACE-Step helper nodes (single file, no other files needed)

  1. Load VAE (CPU, for encoding)          - loads the VAE file but keeps it on the CPU.
  2. VAE Encode Audio (checked, CPU retry) - mode "auto": encode on the GPU, check, redo on the CPU if bad (NaN / inf / near-silent).
                                              mode "cpu_only": always encode on the CPU (skips the GPU attempt).
  3. Latent Arranger                       - re-orders / repeats / replaces blocks of an audio latent so the sampler has to invent
                                              a new arrangement (intro and outro can be protected). Bypass it to switch it off.

Why: on some AMD/ROCm setups (and per ComfyUI issue #14096) the audio VAE encode silently fails for a
fraction of inputs, which turns into silent (blank) songs. The checked node makes that safe without
running everything on the CPU.

Install: put this file in ComfyUI/custom_nodes/ (replace the older copy if present) and restart ComfyUI.
Changes no existing node or file.
"""
import inspect

import torch
import folder_paths
import comfy.sd
import comfy.utils

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


# ---------------------------------------------------------------- 1. CPU VAE loader
class VAELoaderCPU:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae_name": (folder_paths.get_filename_list("vae"),),
            "dtype": (list(_DTYPES.keys()), {"default": "float32"}),
        }}

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "loaders"
    DESCRIPTION = "Loads a VAE and keeps it on the CPU. Feed it to the encoder side only."

    def load_vae(self, vae_name, dtype="float32"):
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        metadata = None
        try:
            sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
        except TypeError:
            sd = comfy.utils.load_torch_file(vae_path)
        params = inspect.signature(comfy.sd.VAE.__init__).parameters
        if "device" not in params:
            raise RuntimeError("[VAELoaderCPU] this ComfyUI version's VAE class has no 'device' argument. "
                               "Please report your ComfyUI version.")
        kwargs = {"sd": sd, "device": torch.device("cpu")}
        if "dtype" in params:
            kwargs["dtype"] = _DTYPES.get(dtype, torch.float32)
        if "metadata" in params:
            kwargs["metadata"] = metadata
        vae = comfy.sd.VAE(**kwargs)
        if hasattr(vae, "throw_exception_if_invalid"):
            vae.throw_exception_if_invalid()
        return (vae,)


# ---------------------------------------------------------------- 2. checked encode
def _core_encode(vae, audio):
    """Use ComfyUI's own VAEEncodeAudio so results match the stock node exactly."""
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS["VAEEncodeAudio"]
    fn = getattr(cls, "FUNCTION", None)
    if fn:
        out = getattr(cls(), fn)(vae=vae, audio=audio)
    else:
        out = cls.execute(vae=vae, audio=audio)
    if isinstance(out, tuple):
        return out[0]
    if hasattr(out, "args"):
        return out.args[0]
    if hasattr(out, "result"):
        return out.result[0]
    return out


def _own_encode(vae, audio):
    """Fallback if the stock node cannot be called: same steps as the stock node."""
    import torchaudio
    sr = audio["sample_rate"]
    wav = audio["waveform"]
    if sr != 44100:
        wav = torchaudio.functional.resample(wav, sr, 44100)
    return {"samples": vae.encode(wav.movedim(1, -1))}


def _encode(vae, audio):
    try:
        return _core_encode(vae, audio)
    except Exception as e:  # noqa
        print("[VAEEncodeAudioChecked] stock encode call failed (%s); using built-in copy" % e)
        return _own_encode(vae, audio)


def _check(latent, min_peak):
    """returns (ok, peak, reason)"""
    s = latent["samples"].float()
    if not bool(torch.isfinite(s).all().item()):
        return False, float("nan"), "NaN/inf in latent"
    peak = float(s.abs().max().item())
    if peak < min_peak:
        return False, peak, "peak %.4f below %.2f (near-silent latent)" % (peak, min_peak)
    return True, peak, "ok"


class VAEEncodeAudioChecked:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "vae": ("VAE",),
            "vae_cpu": ("VAE",),
            "min_peak": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1,
                                   "tooltip": "A latent whose largest value is below this counts as bad. "
                                              "Normal latents of loud music are well above 1."}),
            "mode": (["auto", "cpu_only"], {"default": "auto",
                                           "tooltip": "auto = GPU first, CPU retry if bad. cpu_only = always CPU (slower, most reliable)."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "latent/audio"
    DESCRIPTION = "VAE-encode audio on the GPU; if the result is NaN/inf or near-silent, redo it on the CPU VAE."

    def encode(self, audio, vae, vae_cpu, min_peak=1.0, mode="auto"):
        if mode == "cpu_only":
            lat = _encode(vae_cpu, audio)
            ok, peak, why = _check(lat, 0.0)
            print("[VAEEncodeAudioChecked] CPU-only encode %s (peak %.3f)" % ("OK" if ok else "WARNING: " + why, peak))
            return (lat,)
        lat = _encode(vae, audio)
        ok, peak, why = _check(lat, min_peak)
        if ok:
            print("[VAEEncodeAudioChecked] GPU encode OK (peak %.3f)" % peak)
            return (lat,)
        print("[VAEEncodeAudioChecked] GPU encode BAD: %s -> redoing on CPU" % why)
        try:
            import comfy.model_management as mm
            mm.soft_empty_cache()
        except Exception:  # noqa
            pass
        lat2 = _encode(vae_cpu, audio)
        ok2, peak2, why2 = _check(lat2, min_peak)
        if ok2:
            print("[VAEEncodeAudioChecked] CPU encode OK (peak %.3f)" % peak2)
        else:
            print("[VAEEncodeAudioChecked] WARNING: CPU encode also looks bad (%s). Returning it anyway." % why2)
        return (lat2,)


# ---------------------------------------------------------------- 3. latent arranger
import random as _random


class LatentArranger:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "mode": (["shuffle", "repeat", "noise"], {"default": "shuffle",
                     "tooltip": "shuffle = swap blocks around; repeat = overwrite blocks with copies of other blocks; "
                                "noise = replace blocks with noise so the sampler must invent that part."}),
            "block_seconds": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 60.0, "step": 0.5}),
            "amount": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                 "tooltip": "fraction of the movable blocks that get changed"}),
            "keep_start_seconds": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 120.0, "step": 0.5,
                                             "tooltip": "intro that is never touched"}),
            "keep_end_seconds": ("FLOAT", {"default": 16.0, "min": 0.0, "max": 120.0, "step": 0.5,
                                           "tooltip": "outro that is never touched"}),
            "frames_per_second": ("INT", {"default": 25, "min": 1, "max": 200,
                                          "tooltip": "latent frames per second (ACE-Step 1.5 = 25)"}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "arrange"
    CATEGORY = "latent/audio"
    DESCRIPTION = "Breaks up the timeline of an audio latent (same length out) so the sampler is less likely to copy the reference arrangement."

    def arrange(self, latent, seed, mode="shuffle", block_seconds=8.0, amount=0.5,
                keep_start_seconds=12.0, keep_end_seconds=16.0, frames_per_second=25):
        s = latent["samples"]
        if s.dim() != 3:
            print("[LatentArranger] unexpected latent shape %s - passing through" % (tuple(s.shape),))
            return (latent,)
        T = s.shape[-1]
        blk = max(1, int(round(block_seconds * frames_per_second)))
        ks = int(round(keep_start_seconds * frames_per_second))
        ke = int(round(keep_end_seconds * frames_per_second))
        n = (T - ks - ke) // blk
        if n < 2 or amount <= 0:
            print("[LatentArranger] nothing to do (%d movable blocks, amount %.2f) - passing through" % (max(n, 0), amount))
            return (latent,)
        rng = _random.Random(int(seed))
        k = int(round(amount * n))
        k = max(2, min(n, k)) if mode == "shuffle" else max(1, min(n, k))
        chosen = sorted(rng.sample(range(n), k))
        out = s.clone()

        def sl(i):
            a = ks + i * blk
            return a, a + blk

        if mode == "shuffle":
            perm = chosen[:]
            for _ in range(10):
                rng.shuffle(perm)
                if perm != chosen:
                    break
            for dst, src in zip(chosen, perm):
                a, b = sl(dst)
                c, d = sl(src)
                out[..., a:b] = s[..., c:d]
        elif mode == "repeat":
            for dst in chosen:
                src = rng.choice([i for i in range(n) if i != dst])
                a, b = sl(dst)
                c, d = sl(src)
                out[..., a:b] = s[..., c:d]
        else:  # noise
            g = torch.Generator().manual_seed(int(seed) % (2 ** 63))
            std = float(s.float().std().item())
            for dst in chosen:
                a, b = sl(dst)
                noise = torch.randn(tuple(out[..., a:b].shape), generator=g) * std
                out[..., a:b] = noise.to(out.dtype).to(out.device)
        print("[LatentArranger] mode=%s | %d blocks of %.1fs | changed %d: %s | kept intro %.1fs, outro %.1fs"
              % (mode, n, block_seconds, k, chosen, keep_start_seconds, keep_end_seconds))
        res = dict(latent)
        res["samples"] = out
        return (res,)


NODE_CLASS_MAPPINGS = {"VAELoaderCPU": VAELoaderCPU, "VAEEncodeAudioChecked": VAEEncodeAudioChecked,
                      "LatentArranger": LatentArranger}
NODE_DISPLAY_NAME_MAPPINGS = {"VAELoaderCPU": "Load VAE (CPU, for encoding)",
                              "VAEEncodeAudioChecked": "VAE Encode Audio (checked, CPU retry)",
                              "LatentArranger": "Latent Arranger (audio latent blocks)"}
print("[ACE helpers] loaded: Load VAE (CPU), VAE Encode Audio (checked), Latent Arranger")
