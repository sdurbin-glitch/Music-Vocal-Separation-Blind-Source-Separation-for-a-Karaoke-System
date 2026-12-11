import argparse
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from .NMF_train import NMF_train
from .cluster_bases import cluster_bases


def baseline_stft(mix):
    return librosa.stft(mix, n_fft=2048, hop_length=256, center=False)


def waveform(spectrum, length=None):
    return librosa.istft(spectrum, hop_length=256, center=False, length=length)


def initial_factors(shape):
    bins, frames = shape
    rng = np.random.default_rng(0)
    return rng.random((bins, 20)), rng.random((20, frames))


def fit_components(spectrum):
    return NMF_train(abs(spectrum), *initial_factors(spectrum.shape), 250)


def cluster_masks(basis, activations, labels):
    estimates = [basis[:, labels == i] @ activations[labels == i] for i in range(6)]
    total = np.maximum(sum(estimates), 1e-10)
    groups = [estimate / total for estimate in estimates]
    vocals = groups[2] + groups[3]
    accompaniment = sum(groups[i] for i in (0, 1, 4, 5))
    return groups, vocals, accompaniment


def separate_file(filename, out):
    out.mkdir(parents=True, exist_ok=True)
    mix, rate = librosa.load(filename, sr=None)
    spectrum = baseline_stft(mix)
    basis, activations = fit_components(spectrum)
    labels = cluster_bases(basis, activations, n_clusters=6)
    groups, vocals, accompaniment = cluster_masks(basis, activations, labels)

    for i, mask in enumerate(groups):
        sf.write(out / f"nmf_group_{i}.wav", waveform(mask * spectrum), rate)
    sf.write(out / "vocals_rec.wav", waveform(vocals * spectrum), rate)
    sf.write(out / "accomp_rec.wav", waveform(accompaniment * spectrum), rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Separate a mixture using the six-cluster NMF baseline.")
    parser.add_argument("mixture", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/cache/unsupervised_demo"))
    args = parser.parse_args()
    separate_file(args.mixture, args.out)
