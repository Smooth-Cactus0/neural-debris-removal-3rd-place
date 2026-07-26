"""Model soup: average the weights of several de-poisoned checkpoints into one model.
All start from the same poisoned init + mild fine-tune, so they share a loss basin.
Usage: python make_soup.py <out.pth> <w1.pth> <w2.pth> ...
"""
import sys
import torch

OUT = sys.argv[1]
PATHS = sys.argv[2:]
assert len(PATHS) >= 2

states = []
for p in PATHS:
    ck = torch.load(p, map_location="cpu")
    states.append(ck["model"] if "model" in ck else ck)

keys = states[0].keys()
avg = {}
for k in keys:
    if states[0][k].dtype.is_floating_point:
        avg[k] = sum(s[k].float() for s in states) / len(states)
    else:
        avg[k] = states[0][k]  # non-float (e.g. num_batches) - take first
torch.save({"model": avg}, OUT)
print(f"souped {len(PATHS)} models -> {OUT}")
