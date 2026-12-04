"""SD1.5 cross-attention explainability -- a from-scratch reimplementation of DAAM.

Generates an image with Stable Diffusion 1.5 while capturing the cross-attention
maps, then builds a per-word heatmap grid showing which image regions each prompt
word conditioned. See README.md for the full explanation.
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")  # no GUI backend: save figures to disk instead of showing them
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0

from attn_processor import ExplainabilityAttnProcessor

MODEL_ID = "sd-legacy/stable-diffusion-v1-5"
DEFAULT_PROMPT = "a photo of an astronaut riding a horse on mars"
DEFAULT_SIZE = 64   # common resolution all attention layers are resized to before averaging
DEFAULT_STEPS = 50
DEFAULT_OUT = "images"


def load_pipeline():
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, dtype=torch.float16)
    return pipe.to("cuda")


def install_capturing_processors(unet):
    """Swap every cross-attention (attn2) processor for a capturing one; keep self-attn fast.

    Returns the dict of capturing instances so their maps can be read after generation.
    """
    captured, new = {}, {}
    for name in unet.attn_processors:
        if name.endswith("attn2.processor"):      # cross-attention (image <-> text)
            proc = ExplainabilityAttnProcessor()
            captured[name] = proc
            new[name] = proc
        else:                                     # attn1 (self-attention): leave untouched
            new[name] = AttnProcessor2_0()
    unet.set_attn_processor(new)                  # requires ALL keys (attn1 + attn2)
    return captured


def aggregate_maps(captured, size=DEFAULT_SIZE):
    """Collapse every captured layer into a single (77, size, size) tensor of per-token maps.

    For each layer: keep the conditional CFG half, average over heads, average over the
    denoising steps, then upscale to a common size. Finally average across all layers.
    """
    accum, count = None, 0
    for proc in captured.values():
        per_step = []
        for m in proc.attention_maps:                      # (2*heads, hw, 77)
            cond = m.reshape(2, -1, m.shape[1], 77)[1]      # conditional half -> (heads, hw, 77)
            per_step.append(cond.mean(dim=0))               # average heads -> (hw, 77)
        avg = torch.stack(per_step).mean(dim=0)             # average timesteps -> (hw, 77)

        res = int(avg.shape[0] ** 0.5)                      # 64, 32, 16 or 8
        maps2d = avg.T.reshape(1, 77, res, res).float()     # tokens as channels for interpolate
        up = F.interpolate(maps2d, size=(size, size), mode="bilinear", align_corners=False)
        accum = up if accum is None else accum + up
        count += 1
    return (accum / count).squeeze(0)                       # (77, size, size)


def group_tokens_into_words(tokenizer, prompt):
    """Return [(word, [token indices])], merging BPE sub-tokens (a word ends in '</w>')."""
    ids = tokenizer(prompt).input_ids
    toks = tokenizer.convert_ids_to_tokens(ids)
    eos = ids.index(tokenizer.eos_token_id)                 # first EOS = end of real prompt
    words, cur_ids, cur_txt = [], [], ""
    for i in range(1, eos):                                 # skip BOS; stop before EOS/padding
        cur_ids.append(i)
        cur_txt += toks[i].replace("</w>", "")
        if toks[i].endswith("</w>"):
            words.append((cur_txt, cur_ids))
            cur_ids, cur_txt = [], ""
    return words


def plot_word_grid(image, all_maps, words, path, tau=None):
    """Save a grid of heatmap overlays, one per prompt word.

    If ``tau`` is given (in [0, 1]), overlay a hard BINARY mask instead of the soft
    heatmap: a pixel is "on" when its normalized attribution >= tau (DAAM Eq. 8,
    where the threshold is tau * max and each word's map is max-normalized to 1).
    """
    w, h = image.size
    ncols = 4
    nrows = math.ceil(len(words) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, (word, tids) in zip(axes, words):
        hm = all_maps[tids].mean(dim=0)                     # BPE: average a word's sub-token maps
        hm = (hm - hm.min()) / (hm.max() - hm.min())        # normalize per word (max -> 1)
        hm_big = F.interpolate(
            hm[None, None], size=(h, w), mode="bilinear", align_corners=False
        ).squeeze().numpy()
        ax.imshow(image)
        if tau is None:
            ax.imshow(hm_big, cmap="jet", alpha=0.5)        # soft heatmap
        else:
            mask = hm_big >= tau                            # binary: on/off per pixel
            overlay = np.ma.masked_where(~mask, mask)       # hide the "off" pixels -> image shows through
            ax.imshow(overlay, cmap="autumn", alpha=0.6, vmin=0, vmax=1)
        ax.set_title(word)
        ax.axis("off")

    for ax in axes[len(words):]:                            # hide empty cells in the last row
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path)


def parse_args():
    p = argparse.ArgumentParser(
        description="Per-word cross-attention heatmaps for Stable Diffusion 1.5 (DAAM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="text prompt to generate and explain")
    p.add_argument("-s", "--steps", type=int, default=DEFAULT_STEPS, help="number of denoising steps")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="common resolution for aggregating attention")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducible generation")
    p.add_argument("--tau", type=float, default=None,
                   help="if set (0-1), also save a BINARY grid thresholded at tau*max (DAAM Eq. 8)")
    p.add_argument("-o", "--out", default=DEFAULT_OUT, help="output directory for the images")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    pipe = load_pipeline()
    captured = install_capturing_processors(pipe.unet)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(args.seed)

    image = pipe(args.prompt, num_inference_steps=args.steps, generator=generator).images[0]
    image.save(os.path.join(args.out, "generated.png"))

    all_maps = aggregate_maps(captured, size=args.size)
    words = group_tokens_into_words(pipe.tokenizer, args.prompt)
    plot_word_grid(image, all_maps, words, os.path.join(args.out, "grid.png"))

    outputs = ["generated.png", "grid.png"]
    if args.tau is not None:
        plot_word_grid(image, all_maps, words, os.path.join(args.out, "grid_binary.png"), tau=args.tau)
        outputs.append("grid_binary.png")

    print(f"Done. Wrote {', '.join(os.path.join(args.out, f) for f in outputs)}")


if __name__ == "__main__":
    main()
