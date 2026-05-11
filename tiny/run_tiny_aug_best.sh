#!/bin/bash
# Tiny-track best augmentation recipe.
#
# Reproduces a val loss of ~3.325 (current best on a 1xB200 sweep was 3.3255 at seed=43,
# 3.3268 averaged over seeds 42/43/44), beating the official tiny-track WR (3.332).
#
# Recipe (mixed augmentation, per-doc one-of-three chosen uniformly, no char_noise):
#   method          : mixed (per-aug-doc, uniformly pick one of {bpe_dropout, char_noise, char_drop})
#   aug_frac        : 0.50  (50% of docs aug'd each epoch, the rest canonical)
#   aug_last_step   : 0     (aug on for full schedule)
#   bpe_dropout_p   : 0.05  (when bpe_dropout is the chosen aug method for a doc)
#   char_noise_rate : 0     (effectively disables the noise branch -> mixed picks bpe or drop)
#   char_drop_rate  : 0.01
#   lr_multiplier   : 0.8
#   aug_seed        : 43
#
# Tested on 1xB200 (FA2). Should run on 8xH100 (FA3) without changes.

set -euo pipefail

cd "$(dirname "$0")/.."

torchrun --standalone --nproc_per_node=8 tiny/train_aug.py \
    --device-batch-size 32 \
    --aug-method mixed \
    --aug-frac 0.50 \
    --aug-last-step 0 \
    --bpe-dropout-p 0.05 \
    --char-noise-rate 0 \
    --char-drop-rate 0.01 \
    --lr_multiplier 0.8 \
    --aug-seed 43 \
    "$@"
