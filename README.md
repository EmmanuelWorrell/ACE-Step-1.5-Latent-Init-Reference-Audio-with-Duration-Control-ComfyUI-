# ACE-Step 1.5 — Latent-Init Reference Audio (ComfyUI) v2.6.1

A ComfyUI workflow that makes music with ACE-Step 1.5 (four sampler "slots": Turbo, SFT/Turbo-Shift1, Turbo XL, SFT XL)
and uses a **reference song** to steer the voice and, optionally, some of the music. Ollama can write the tags,
lyrics and song title, or you can type your own.

It is built on the Civitai workflow *"ACE Step 1.5 XL Turbo and SFT – TEXT to AUDIO model with Ollama"*
(model 2375403). The reference-audio parts were developed and tested on one machine
(Windows, AMD Radeon RX 9070 XT 16 GB, ComfyUI 0.49.0, PyTorch 2.9.1 + ROCm 7.2.1). Other setups are untested.

**v2.6 and v2.6.1 contain no new generation logic compared to v2.5.2.** It adds notes inside the workflow, this README,
and fixes one bug (see "The 190 bug" below).

---

## Files

| File | Required? | What it is |
|---|---|---|
| `ACE-Step 1.5 — Latent-Init Reference Audio (ComfyUI) v2.6.1.json` | yes | the workflow |
| `comfyui_latent_arranger_v2.py` | yes | Latent Arranger v2 (node 730) |
| `comfyui_vae_loader_cpu.py` | yes | Load VAE (CPU) and VAE Encode Audio (checked). It also contains an older Latent Arranger that this workflow does not use |
| `comfyui_ace_hint_strength.py` | yes | Reference Content Strength dial (4 nodes). **Updated in v2.6**: replace your old copy |
| `comfyui_ace_bincount_guard.py` | optional | retries the "bincount" crash once and turns async weight offload off (see Known issues) |

Put the `.py` files in `ComfyUI/custom_nodes/` and restart ComfyUI. Node packs needed: rgthree-comfy, ComfyUI-Easy-Use,
comfyui-ollama, ComfyUI-DynPromptSimplified, comfyui-audio-expo (Save Audio with Tags).

## Quick start

1. Load a reference song in **Load Audio** (Reference Audio group).
2. Set **Duration in Seconds**. The reference is looped once and trimmed to this length, so the maximum is 2× the file length.
3. Use the **Ollama ON/OFF** toggle. With Ollama off, type your tags and lyrics into the "Own" boxes.
   Song titles still come from Ollama.
4. Enable the slots you want and queue. Keep seeds fixed and change one setting at a time when comparing.

## How the reference is used

The reference audio is used twice:

1. **Starting latent.** The trimmed full mix is encoded (node 399, CPU) and goes through **Latent Arranger v2** (node 730), which mixes it with
   noise matched to its statistics. `reference_strength` 1.0 = unchanged, 0.0 = pure noise. Lower values give more original music;
   raise the samplers' denoise as you lower it.
2. **Voice.** The same trimmed audio is encoded (node 728, CPU) and attached to the conditioning by ComfyUI's own
   `ReferenceTimbreAudio` node (729; 731 for the SFT XL negative prompt).

**An important limit (from reading ComfyUI's ACE-Step code):** with a timbre reference attached, the model also receives the reference's
melody, words and arrangement at every denoising step, not only its voice. ComfyUI offers no way to keep one and drop the other.
That is why results can sound like a cover of the reference, and why raising denoise high enough to lose that also loses the voice
(in tests the voice drifted at denoise 0.85 and above). The Content Strength dial below is an attempt to loosen this trade-off.

## What changed compared with the older builds

| Version | Change | Why |
|---|---|---|
| v2.0 (original) | Latent-init with duration control, checked/CPU encode, core `ReferenceTimbreAudio` | baseline |
| v2.3 | Timbre encoder now reads the **trimmed** reference (node 728 ← 710) | the untrimmed file was padded with silence when shorter than the song, so the voice drifted partway through |
| v2.3 | SFT XL **negative prompt** passes through `ReferenceTimbreAudio` (node 731) | without it, positive and negative differed in their reference context and CFG 7.3 amplified the difference into static noise |
| v2.3 | Node 176 (song-title prompt) takes lyrics from the Any Switch (136) | with Ollama off it received an empty lyrics input and crashed |
| v2.5 | Reference Content Strength master + 4 dials | try to fade the reference's content while keeping the voice |
| v2.5.2 | Slot 2: CFG 1.01, ModelSamplingAuraFlow bypassed. Slot 4: CFG 8.9, AuraFlow bypassed | clearer pronunciation (the author's own tests) |
| v2.6 | Notes rewritten/added, README, master strength fixed to 1.0, dial node clamps and reports its real input | documentation and one bug fix |
| v2.6.1 | Unused vocal-separation (702) and timbre-adapter (727) nodes removed; notes and README updated | fewer dependencies, no missing-node warning |

### The 190 bug (v2.5 and v2.5.2)

The master strength float was copied from the duration node and carried its saved value, **190**. Values above 1 count as "off", so in v2.5 and
v2.5.2 **the dials were almost certainly never active**: every console log from those versions said "strength 1.0 = unchanged". If you believed you were testing the dial in those
versions, you were not. v2.6 ships the master at **1.0 (off)**, which matches how those versions were really running. The updated node now prints the actual input value and a warning
if it is outside 0–1.

## Settings that worked in testing

These come from the author's own listening notes, not from a controlled study.

- **Turbo slot, more original music with the voice kept** (2026-12-23): `reference_strength` 0.35, denoise 0.65, CFG 3.0, timbre reference on.
- **Slot 2** (the model file is *Turbo_Shift1*, a distilled variant, not a real SFT): CFG **1.01**, ModelSamplingAuraFlow bypassed.
  CFG 3 with shift 3 gave garbled, distorted audio. Sounds jazzier than the other slots.
- **Slot 4** (SFT XL, base/turbo merge): euler / normal / 46 steps, CFG **8.9**, AuraFlow bypassed, APG 1.05 / 1.3 / 0.0.
  If words are unclear, raise `norm_threshold` in steps (1.6, 2.0).
- The file ships with `reference_strength` 0.50 and denoise 0.55 on all four samplers. `amount` 1.0 and `block_seconds` 8 on node 730 are the author's
  defaults; `block_seconds` has no effect at `amount` 1.0.
- Do not describe a different voice in the caption than the reference has (for example "soprano" with a deep reference). Prompt weighting such as
  `(word:1.4)` is switched off in ACE-Step's text encoder.

## Reference Content Strength dial (experimental, untested)

Master value 1.0 = off. Lower (0.7, then 0.4) fades the reference's melody/words/arrangement toward the model's "silence" latent, giving the text prompt more
influence while leaving the voice embedding alone. Check the console for `patched a model clone, strength 0.70`. If it says OFF or WARNING it is not active.
I could not test it on real audio, so expect that it may need adjusting or may add artifacts in the middle of its range.

## Known issues

- **`bincount only supports 1-d non-negative integral inputs`** (SFT XL, at step 0, usually on the 2nd or 3rd run of a session).
  A debug line showed the model's order mask holding the value −4745668104152580096 right after being created as zeros, which points to GPU memory /
  async weight offloading on AMD and not to this workflow. Try, in order: `comfyui_ace_bincount_guard.py`; launching with `--disable-async-offload`
  (then `--disable-pinned-memory`); restarting ComfyUI between long sessions. Whether the guard fully fixes it is not confirmed.
- **Memory on 16 GB cards:** the XL model (~9.5 GB) and text encoder (~9.1 GB) swap on every run. A `loaded partially` line before a slow run means VRAM is short.
- **Length:** maximum duration is 2× the reference file; XL models were reported to produce blank output above about 190–200 s (unconfirmed).
- **`generate_audio_codes`:** ComfyUI ignores the LM codes when a timbre reference is attached, yet crashes seemed to change with this toggle. Unexplained; try the other setting if a slot crashes.
- **Ollama OFF:** tags and lyrics come from the "Own" boxes. Song titles still use Ollama.
- If a ComfyUI, driver or custom-node update breaks the workflow, go back to the previous build. Keep a working portable copy.

## Tried and dropped

A vocal-only reference chain (v2.4: separate the vocals, loop a 30-second excerpt, feed it to the timbre encoder) was tried and abandoned: it produced a clean copy
of the reference's vocals and lyrics, because the reference's content reaches the model as well as its voice. Those leftover nodes (702 and 727) were removed in v2.6.1.
