"""Compute Metal KL-NMF factors for the non-pilot test songs."""
import os
import tempfile
import time

import numpy as np

from data.paths import CACHE, DATA
from experiments.quantitative import PILOT, SPLIT, require_file
from methods.supervised_nmf.final_nmf import mono
from .NMF_baseline import baseline_stft, initial_factors
from .gpu_kl import factor


def compute(song):
    dest=CACHE/"factors"/(song+".npz")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    mixture = DATA / "test" / song / "mixture.wav"
    require_file(mixture)
    x = mono(mixture)
    mag = abs(baseline_stft(x))
    t=time.monotonic()
    b, w = factor(mag, *initial_factors(mag.shape))
    if not np.isfinite(b).all() or not np.isfinite(w).all():
        raise ValueError(f"Non-finite factors for {song}")
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        np.savez(f,basis=b,activations=w)
    os.replace(f.name,dest)
    print(f"Metal factors | {song} | {time.monotonic()-t:.1f}s", flush=True)


if __name__ == "__main__":
    for song in SPLIT["test"]:
        if song in PILOT:
            continue
        compute(song)
