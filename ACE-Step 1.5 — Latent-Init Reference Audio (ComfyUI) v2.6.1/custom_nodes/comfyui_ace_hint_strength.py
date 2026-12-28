"""
ACE Reference Content Strength  -  single-file ComfyUI custom node (opt-in, changes nothing until it is wired in)

Background (read from ComfyUI's ACE-Step 1.5 code): when a ReferenceTimbreAudio reference is attached, the model does
two things with it:
  1. a timbre encoder turns it into a voice embedding (this is what you want to keep), and
  2. the reference is tokenized and decoded into "hint" latents that are concatenated to the audio being denoised on
     EVERY step. These hints carry the reference's melody, words and arrangement (a "cover" signal).

This node sits on the MODEL line (just before a sampler) and fades only part 2. For every denoising step it replaces
    hints  ->  strength * hints + (1 - strength) * silence_latent
so the text prompt (which reaches the model through a different route) gets more influence.
The voice embedding (part 1) is not touched.

    strength = 1.0  -> node does nothing (the model is returned unchanged, identical to not having the node)
    strength = 0.0  -> hints are replaced by the model's own "silence" latent (no reference content at all)

It works by adding a per-model object patch to a CLONE of the model, so other models / other samplers are unaffected, and
bypassing or removing the node switches it off. If this ComfyUI version has a different ACE-Step model layout, the node
prints a warning and returns the model unchanged.

Install: put this file in ComfyUI/custom_nodes/ and restart ComfyUI.
"""
import torch

_PRINTED = {"n": 0}


def _make_wrapper(orig, strength):
    def prepare_condition(text_hidden_states, text_attention_mask,
                          lyric_hidden_states, lyric_attention_mask,
                          refer_audio_acoustic_hidden_states_packed, refer_audio_order_mask,
                          src_latents, chunk_masks, is_covers,
                          precomputed_lm_hints_25Hz=None, audio_codes=None):
        enc_hidden, enc_mask, ctx = orig(
            text_hidden_states, text_attention_mask,
            lyric_hidden_states, lyric_attention_mask,
            refer_audio_acoustic_hidden_states_packed, refer_audio_order_mask,
            src_latents, chunk_masks, is_covers,
            precomputed_lm_hints_25Hz=precomputed_lm_hints_25Hz, audio_codes=audio_codes)
        try:
            c = int(src_latents.shape[-1])            # number of latent channels (64); the rest of ctx is the chunk mask
            hints = ctx[..., :c]
            from comfy.ldm.ace.ace_step15 import get_silence_latent
            sil = get_silence_latent(int(ctx.shape[1]), ctx.device).movedim(1, 2)   # [1, T, C]
            sil = sil.to(device=ctx.device, dtype=ctx.dtype)
            mixed = hints * strength + sil * (1.0 - strength)
            ctx = torch.cat([mixed, ctx[..., c:]], dim=-1)
            if _PRINTED["n"] < 2:
                _PRINTED["n"] += 1
                print("[ACEReferenceContentStrength] active: reference content strength %.2f "
                      "(hints %s, silence %s)" % (strength, tuple(hints.shape), tuple(sil.shape)))
        except Exception as e:  # noqa - never break sampling because of this node
            if _PRINTED["n"] < 2:
                _PRINTED["n"] += 1
                print("[ACEReferenceContentStrength] could not apply (%s) - using the unmodified context" % (e,))
        return enc_hidden, enc_mask, ctx
    return prepare_condition


class ACEReferenceContentStrength:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "1.0 = off (same as no node). Lower = the reference's melody/words/arrangement "
                                              "fade out and the text prompt gets more influence. The voice embedding is not affected."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = "Fades the reference-content hints that ACE-Step 1.5 receives with a timbre reference (keeps the voice)."

    def apply(self, model, strength=1.0):
        raw = float(strength)
        strength = min(max(raw, 0.0), 1.0)
        if raw != strength:
            print("[ACEReferenceContentStrength] WARNING: strength input was %s (valid range 0 to 1); using %.2f" % (raw, strength))
        if strength >= 0.999:
            print("[ACEReferenceContentStrength] strength %s -> OFF (model unchanged)" % (raw,))
            return (model,)
        try:
            dm = model.model.diffusion_model
            orig = getattr(dm, "prepare_condition", None)
            if orig is None or not callable(orig) or not hasattr(dm, "decoder"):
                raise RuntimeError("this model has no ACE-Step 1.5 prepare_condition")
            m = model.clone()
            m.add_object_patch("diffusion_model.prepare_condition", _make_wrapper(orig, strength))
            _PRINTED["n"] = 0
            print("[ACEReferenceContentStrength] patched a model clone, strength %.2f" % strength)
            return (m,)
        except Exception as e:  # noqa
            print("[ACEReferenceContentStrength] WARNING: not applied (%s) - model returned unchanged" % (e,))
            return (model,)


NODE_CLASS_MAPPINGS = {"ACEReferenceContentStrength": ACEReferenceContentStrength}
NODE_DISPLAY_NAME_MAPPINGS = {"ACEReferenceContentStrength": "ACE Reference Content Strength (keep voice, fade arrangement)"}
print("[ACEReferenceContentStrength] loaded")
