# SD1.5 Cross-Attention Explainability

A from-scratch reimplementation of **DAAM** (Diffusion Attentive Attribution Maps) for **Stable Diffusion 1.5**.

Given a text prompt, this project shows **which regions of the generated image each word is responsible for**. It does so by capturing the U-Net's *cross-attention* maps during generation, aggregating them across attention heads, denoising steps, and network layers, and overlaying the result on the image as a per-word heatmap.

The idea comes from:

> **What the DAAM: Interpreting Stable Diffusion Using Cross Attention**
> Raphael Tang, Linqing Liu, Akshat Pandey, Zhiying Jiang, Gefei Yang, Karun Kumar, Pontus Stenetorp, Jimmy Lin, Ferhan Ture.
> *ACL 2023.* [arXiv:2210.04885](https://arxiv.org/abs/2210.04885) · [official code](https://github.com/castorini/daam)

DAAM's key observation: text enters a diffusion U-Net exclusively through cross-attention, and the attention scores are already normalized in `[0, 1]`. So the attention map for a given token *is* a word→pixel attribution map — no gradients or perturbations needed. This repo rebuilds that pipeline by hand to understand Stable Diffusion from the inside.

## Results

Prompt: `a photo of an astronaut riding a horse on mars`

| Generated image | Per-word attention |
| --- | --- |
| ![generated](images/generated.png) | ![grid](images/grid.png) |

Notice how **astronaut** lights up the helmet and torso, **horse** the animal's body, **riding** the contact zone between them, and **mars** the whole background/terrain. Function words like *a*, *of*, *an* and *on* have no clear visual referent and scatter toward the image borders — which matches the paper's finding that determiners and conjunctions attend diffusely while nouns and verbs localize sharply.

### Binary masks

Pass `--tau` to also get a hard, thresholded version (DAAM Eq. 8): a pixel is "on" when its attribution ≥ `tau · max`. With `tau = 0.4` (the paper's best value) the soft heatmaps collapse into crisp blobs, turning the attribution into a rough unsupervised segmentation.

![binary grid](images/grid_binary.png)

## Installation

Requires an NVIDIA GPU with CUDA and [`uv`](https://github.com/astral-sh/uv). The first run downloads the SD1.5 weights (~4 GB) from the Hugging Face Hub.

```bash
git clone <your-repo-url>
cd sd15-explainability

# Create the environment and install the locked dependencies
uv sync

# Generate the image and the per-word heatmap grid (written to images/)
uv run python main.py

# ...or analyze any prompt, with options:
uv run python main.py --prompt "a red sports car on a mountain road" --steps 50 --seed 0
```

CLI options (`--help`):

| Flag | Default | Description |
| --- | --- | --- |
| `-p`, `--prompt` | astronaut demo | text prompt to generate and explain |
| `-s`, `--steps` | `50` | number of denoising steps |
| `--size` | `64` | common resolution for aggregating attention |
| `--seed` | random | seed for reproducible generation |
| `--tau` | off | if set (0–1), also save a binary-mask grid thresholded at `tau·max` (DAAM Eq. 8) |
| `-o`, `--out` | `images` | output directory |

## How it works

The whole trick lives in the attention layers of the U-Net. The pipeline, step by step:

1. **Find the cross-attention layers.** `unet.attn_processors` exposes two kinds of attention: `attn1` (self-attention, image↔image) and `attn2` (**cross-attention, image↔text**). Only the `attn2` modules see the prompt. In SD1.5 there are 16 of them, spread across the down-blocks (6), the mid-block (1), and the up-blocks (9) — not just one location.

2. **Swap the attention processor.** SD1.5's default `AttnProcessor2_0` computes attention with the fused `F.scaled_dot_product_attention` kernel, which produces the result and discards the attention matrix inside a single CUDA call — so there is nothing to hook. Instead we replace the processor (`unet.set_attn_processor`) with [`ExplainabilityAttnProcessor`](attn_processor.py), which computes attention the explicit way (`attn.get_attention_scores`) and **saves the attention matrix** before using it. Each captured map has shape `(batch·heads, h·w, 77)`; the last dimension (77) is the CLIP token axis.

3. **Generate normally.** We just call `pipe(prompt)`. The swapped processors capture a map on every forward pass, so nothing about the denoising loop changes.

4. **Keep the conditional half.** Classifier-free guidance runs the U-Net twice per step — once on the empty prompt, once on the real one — batched together. We keep only the conditional half (the real prompt) and average over the attention heads.

5. **Aggregate and overlay.** Average over all denoising steps, mix all layers together (see below), upscale to image resolution, and overlay each token's map on the generated image. BPE sub-tokens belonging to the same word (e.g. `skate` + `boarding</w>`) are averaged into a single per-word heatmap.

## Deep dive: mixing all the attention layers

This is the least obvious part, so it gets its own section.

A single cross-attention layer gives a **bad** heatmap, and a single denoising step gives an even worse one. The usable signal only appears when you aggregate along **three different axes**, each cancelling a different kind of noise:

- **Heads** — each of the 8 attention heads learns a different pattern; averaging them takes their consensus.
- **Time (denoising steps)** — early steps operate on near-pure noise, late steps on an almost-finished image. No single step is trustworthy; averaging the whole trajectory is like a long-exposure photograph where the noise cancels and the stable structure remains.
- **Layers / resolution** — this is the subtle one.

The 16 cross-attention layers do **not** all operate at the same resolution. Because the U-Net down-samples and then up-samples the latent, the attention maps come out at different spatial scales:

| Block | Latent resolution | Role in the heatmap |
| --- | --- | --- |
| `down_blocks.0`, `up_blocks.3` | 64×64 | fine detail / edges, but noisy and diffuse |
| `down_blocks.1`, `up_blocks.2` | 32×32 | mid-level shapes |
| `down_blocks.2`, `up_blocks.1` | 16×16 | **strong semantics** ("this is the astronaut") |
| `mid_block`, `up_blocks.0` | 8×8 | coarsest, global layout |

The low-resolution layers (16×16, 8×8) carry the **semantic "where"** — each cell covers a big chunk of the image, so the attention is sharp and object-aware — while the high-resolution layers (64×64) add **fine detail** but are individually noisy. Neither is enough alone.

To combine them, every layer's map is **bilinearly upscaled to a common resolution** and then averaged (DAAM, Eq. 6, sums over heads, layers and time). Because the low-res layers provide the clean semantic skeleton and the high-res layers paint the detail on top, the combined map is both well-localized *and* detailed — the "blurry blob" of any single layer becomes a clean, interpretable heatmap. The paper explicitly shows (Appendix A.1) that dropping either the layer or the time aggregation measurably degrades the result.

In code this is the core of [`aggregate_maps`](main.py): for each layer it keeps the conditional half, averages heads and time into an `(h·w, 77)` map, reshapes it back to that layer's native 2D resolution, `F.interpolate`s it up to a shared `64×64`, and accumulates — finally dividing by the layer count.

## Citation

```bibtex
@inproceedings{tang2023daam,
  title={What the {DAAM}: Interpreting Stable Diffusion Using Cross Attention},
  author={Tang, Raphael and Liu, Linqing and Pandey, Akshat and Jiang, Zhiying and Yang, Gefei and Kumar, Karun and Stenetorp, Pontus and Lin, Jimmy and Ture, Ferhan},
  booktitle={Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2023}
}
```
