"""Standalone smoke test for AsyncAugCache. No GPU, no training."""
import os, sys, time, types
import torch
import tiktoken
import numpy as np

# Stub things the script needs at import time without spinning up a training run.
# We can't `import` train_aug.py cleanly because top-level args.parse fires; copy the
# augmentation classes by exec'ing the relevant chunk.
sys.argv = ["test_aug.py"]  # so argparse doesn't choke on pytest-style args
# Bypass print0 dependency by stubbing the module-level print0 name before import.
import builtins
def print0(s="", **kw):
    print(s, **kw)
# Inject into the module namespace expected by AsyncAugCache.
# Easiest path: read the class definitions from train_aug.py and exec them in a fresh namespace.
ns = {"__name__": "_aug_test", "torch": torch, "np": np, "time": time, "os": os, "print0": print0}
src_lines = open(os.path.join(os.path.dirname(__file__), "tiny/train_aug.py")).readlines()
# Slice from "import threading" line up to and including AsyncAugCache class end (just before next "# ===" header)
start = next(i for i, l in enumerate(src_lines) if l.startswith("import threading"))
end   = next(i for i in range(start, len(src_lines)) if "Dataloader: BOS-aligned" in src_lines[i])
# Back up to the section banner above it (the "# ====" line)
while end > 0 and not src_lines[end].startswith("# ====="):
    end -= 1
exec("".join(src_lines[start:end]), ns)
StepCounter      = ns["StepCounter"]
AsyncAugCache    = ns["AsyncAugCache"]

BOS_ID = 50256
DATA_DIR = os.path.join(os.path.dirname(__file__), "fineweb_data")
encoder = tiktoken.get_encoding("gpt2")

print(f"Loading canonical doc tokens from {DATA_DIR}/fineweb_train.pt ...")
data = torch.load(os.path.join(DATA_DIR, "fineweb_train.pt"), weights_only=True)
all_tokens = data["tokens"].long()
raw_doc_starts = data["doc_starts"].long()
doc_ends = torch.cat([raw_doc_starts[1:], torch.tensor([all_tokens.numel()])])
canonical = [all_tokens[s:e] for s, e in zip(raw_doc_starts.tolist(), doc_ends.tolist())]
print(f"  {len(canonical)} docs, {sum(d.numel() for d in canonical):,} total tokens")

# Use a small subset for the smoke test so it's fast.
SUBSET = 500
canonical_sub = canonical[:SUBSET]
n_tok_sub = sum(d.numel() for d in canonical_sub)
print(f"Smoke-testing on {SUBSET} docs ({n_tok_sub:,} tokens)")

def check(method, params, expected_changed=True):
    print(f"\n=== {method} params={params} ===")
    cache = AsyncAugCache(canonical_sub, num_epochs=2, method=method, params=params,
                          encoder=encoder, bos_id=BOS_ID)
    t0 = time.time()
    e1 = cache.get(1, timeout=120)
    print(f"  epoch 1 ready in {time.time()-t0:.1f}s, {len(e1)} docs")
    t0 = time.time()
    e2 = cache.get(2, timeout=120)
    print(f"  epoch 2 ready in {time.time()-t0:.1f}s, {len(e2)} docs")

    # Sanity: same number of docs, all start with BOS, len > 1.
    assert len(e1) == len(canonical_sub) == len(e2)
    for i in range(min(5, len(e1))):
        assert e1[i][0].item() == BOS_ID, f"missing BOS at doc {i}"
        assert e2[i][0].item() == BOS_ID
        assert e1[i].numel() > 1, f"empty aug doc {i} epoch 1"
        assert e2[i].numel() > 1, f"empty aug doc {i} epoch 2"

    # Length comparison vs canonical
    can_lens = np.array([d.numel() for d in canonical_sub])
    e1_lens  = np.array([d.numel() for d in e1])
    e2_lens  = np.array([d.numel() for d in e2])
    print(f"  canonical lens: mean={can_lens.mean():.1f} med={np.median(can_lens):.1f}")
    print(f"  epoch 1   lens: mean={e1_lens.mean():.1f} med={np.median(e1_lens):.1f}")
    print(f"  epoch 2   lens: mean={e2_lens.mean():.1f} med={np.median(e2_lens):.1f}")
    if expected_changed:
        # Some docs should have differed in length from canonical or in token content.
        n_diff_len = (e1_lens != can_lens).sum()
        # Also content-different even if same length
        n_diff_content = sum(1 for i in range(len(e1)) if e1[i].numel() == canonical_sub[i].numel()
                             and not torch.equal(e1[i], canonical_sub[i]))
        print(f"  docs with different length:   {n_diff_len}/{len(e1)}")
        print(f"  docs same len, diff content:  {n_diff_content}/{len(e1)}")
        assert n_diff_len + n_diff_content > 0, "augmentation produced no changes"

    # Decode a sample to eyeball
    idx = 0
    print("\n  -- canonical[{}] (first 200 chars) --".format(idx))
    print("  " + encoder.decode(canonical_sub[idx].tolist()[1:])[:200])
    print("  -- aug epoch1 [{}] (first 200 chars) --".format(idx))
    print("  " + encoder.decode(e1[idx].tolist()[1:])[:200])
    print("  -- aug epoch2 [{}] (first 200 chars) --".format(idx))
    print("  " + encoder.decode(e2[idx].tolist()[1:])[:200])
    return cache

print("\n############## char_noise ##############")
check("char_noise", {"char_noise_rate": 0.10, "seed": 42})

print("\n############## bpe_dropout ##############")
check("bpe_dropout", {"bpe_dropout_p": 0.10, "seed": 42})

print("\nAll smoke tests passed.")
