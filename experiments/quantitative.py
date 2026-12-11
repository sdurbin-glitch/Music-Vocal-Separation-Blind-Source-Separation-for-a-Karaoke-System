"""Paired, full-track project benchmark. Each finished method/track is checkpointed."""
import argparse
import csv
import io
import json
import os
import tempfile
import time

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from data.paths import CACHE, DATA, DATA_DIR, MANIFEST, RESULTS
from .blocked_eval import score_sources
from methods.supervised_nmf.final_nmf import RATE, mono, references, song_info, read_model, save_audio
from methods.unsupervised_nmf.NMF_baseline import baseline_stft, cluster_masks, fit_components, waveform
from methods.unsupervised_nmf.cluster_bases import cluster_bases
from methods.supervised_nmf.nmf import separate

SPLIT = json.loads((DATA_DIR / "full_split.json").read_text())
PILOT = json.loads(MANIFEST.read_text())["test"]


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(path)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(f.name, path)


def baseline_waveform(spectrum, length):
    # Match the team's PCM16 output and zero-pad the last incomplete STFT hop.
    audio = waveform(spectrum, length)
    with io.BytesIO() as wav:
        sf.write(wav, audio, RATE, format="WAV", subtype="PCM_16")
        wav.seek(0)
        return sf.read(wav, dtype="float32")[0]


def unsupervised(mix, song, use_cache=True):
    z = baseline_stft(mix)
    cache = CACHE / "factors" / (song + ".npz")
    if use_cache and cache.is_file():
        with np.load(cache) as factors:
            basis = factors["basis"].astype(float)
            activations = factors["activations"].astype(float)
        backend = "Metal float32"
    else:
        basis, activations = fit_components(z)
        backend = "team NumPy float64"
    labels = cluster_bases(basis, activations, n_clusters=6)

    # The baseline assigns clusters 2 and 3 to vocals. Work in blocks to fit a full song.
    masks = np.empty((2, *z.shape), dtype=float)
    for start in range(0, z.shape[1], 512):
        span = slice(start, start + 512)
        _, vocals, accompaniment = cluster_masks(basis, activations[:, span], labels)
        masks[0, :, span] = vocals
        masks[1, :, span] = accompaniment

    estimates = [baseline_waveform(mask * z, len(mix)) for mask in masks]
    return estimates, dict(labels=labels.tolist(), tail_padding=len(mix) % 256, backend=backend)


def checkpoint(method,song):
    return CACHE/"tracks"/method/(song+".json")


def run_track(method,song):
    target=checkpoint(method,song)
    if target.is_file():
        return
    started=time.monotonic()
    folder=DATA/"test"/song
    info=song_info(folder)
    mix=mono(folder/"mixture.wav")
    print(f"Separating {method} | {song}",flush=True)
    if method == "unsupervised":
        # The three published pilot runs used the original NumPy fit.
        estimates, details = unsupervised(mix, song, use_cache=song not in PILOT)
    elif method in ("supervised", "supervised_no_l1"):
        selection=json.loads((RESULTS/"selection.json").read_text())
        dv,da,model=read_model(RESULTS/selection["model"])
        if set(model["train"]) & set(SPLIT["test"]+SPLIT["validation"]):
            raise ValueError("Training overlap")
        penalty = 0.0 if method == "supervised_no_l1" else selection["lambda"]
        estimates=separate(mix, dv, da, penalty)
        details=dict(K=model["rank"],penalty=penalty)
    else:
        raise ValueError(f"Unknown NMF method: {method}")
    estimates=np.asarray(estimates,dtype=np.float32)
    if estimates.shape != (2,len(mix)) or not np.isfinite(estimates).all():
        raise ValueError(f"Invalid estimate: {song}/{method}")
    if song in PILOT and method != "supervised_no_l1":
        save_audio(CACHE / "audio" / method / song, estimates, exist_ok=True)
    print(f"Scoring {method} | {song}",flush=True)
    ref=np.stack(references(folder))
    scores = [dict(song=song, method=method, **row) for row in score_sources(mix, ref, estimates)]
    details["evaluator"] = "fixed-label BSS Eval sources, museval"
    atomic_json(target,dict(song=song,method=method,seconds=info.duration,samples=info.frames,
                    time_seconds=round(time.monotonic()-started,2),details=details,scores=scores))
    print(f"Done {method} | {song} | SDR {scores[0]['SDR']:.2f} / {scores[1]['SDR']:.2f} | {time.monotonic()-started:.0f}s",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["unsupervised","supervised"])
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--song")
    args=p.parse_args()
    songs=[args.song] if args.song else PILOT if args.pilot else SPLIT["test"]
    with threadpool_limits(limits=2):
        for song in songs:
            if song not in SPLIT["test"]:
                raise ValueError(song)
            run_track(args.method,song)
