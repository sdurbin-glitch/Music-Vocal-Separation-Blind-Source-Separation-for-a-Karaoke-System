"""Train source-specific NMF dictionaries, separate a mixture, or evaluate whole songs."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from data.paths import ICA_LOG, MANIFEST
from .nmf import FFT, HOP, RATE, SOURCES, learn_dictionary, sample_training_frames, separate


STEMS = ("mixture", "vocals", "drums", "bass", "other")


def split_names(manifest):
    names = json.loads(manifest.read_text())
    entries = names["train"] + names["test"]
    if not names["train"] or not names["test"] or len(set(entries)) != len(entries):
        raise ValueError("Need unique, disjoint train and test songs")
    if any(Path(s).name != s or s in ("", ".", "..") for s in entries):
        raise ValueError("Expected song folder names in manifest")
    return names


def song_info(folder):
    infos = [sf.info(folder / f"{stem}.wav") for stem in STEMS]
    if len({(i.frames, i.channels, i.samplerate) for i in infos}) != 1:
        raise ValueError(f"Misaligned stems in {folder}")
    info = infos[0]
    if info.samplerate != RATE or info.channels != 2 or info.frames < FFT:
        raise ValueError(f"Expected 44.1-kHz stereo MUSDB18-HQ audio: {folder}")
    return info


def mono(path, start=0, frames=-1):
    audio, rate = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    if rate != RATE or len(audio) < FFT or not np.isfinite(audio).all():
        raise ValueError(f"Expected finite 44.1-kHz audio of at least {FFT} samples: {path}")
    return audio.mean(axis=1)


def references(folder, start=0, frames=-1):
    vocal = mono(folder / "vocals.wav", start, frames)
    accomp = mono(folder / "drums.wav", start, frames)
    for stem in ("bass", "other"):
        accomp += mono(folder / f"{stem}.wav", start, frames)
    return vocal, accomp


def train(data, manifest, model, rank, iterations=600):
    names = split_names(manifest)["train"]
    rng = np.random.default_rng(42)
    vocal_frames, accompaniment_frames = [], []
    segments = {}
    for song in names:
        folder = data / "train" / song
        length = song_info(folder).frames
        count = min(8 * RATE, length)
        starts = [max(0, min(length - count, int(p * length) - count // 2))
                  for p in (.2, .4, .6, .8)]
        segments[song] = starts
        excerpts = [references(folder, start, count) for start in starts]
        vocals, accompaniment = zip(*excerpts)
        vocal_frames.append(sample_training_frames(vocals, rng, 600, RATE, 1e-8))
        accompaniment_frames.append(sample_training_frames(accompaniment, rng, 600, RATE, 1e-8))

    dv, vocal_steps = learn_dictionary(vocal_frames, rank, 42, iterations)
    da, accompaniment_steps = learn_dictionary(accompaniment_frames, rank, 42, iterations)
    metadata = dict(train=names, rate=RATE, fft=FFT, hop=HOP, rank=rank, seed=42,
                    loss="frobenius", max_iterations=iterations, fitted_iterations=[vocal_steps, accompaniment_steps],
                    frames_per_source=[sum(p.shape[1] for p in parts) for parts in (vocal_frames, accompaniment_frames)],
                    training_starts_samples=segments, excerpt_seconds=8, sklearn=version("scikit-learn"))
    model.parent.mkdir(parents=True, exist_ok=True)
    with model.open("xb") as f:
        np.savez(f, vocals=dv, accompaniment=da, metadata=json.dumps(metadata))
    print(json.dumps(metadata, indent=2), flush=True)


def read_model(path):
    with np.load(path, allow_pickle=False) as model:
        meta = json.loads(model["metadata"].item())
        if (meta["rate"], meta["fft"], meta["hop"]) != (RATE, FFT, HOP):
            raise ValueError("Model preprocessing does not match this separator")
        return model["vocals"], model["accompaniment"], meta


def save_audio(folder, estimates, exist_ok=False):
    folder.mkdir(parents=True, exist_ok=exist_ok)
    for source, audio in zip(SOURCES, estimates):
        sf.write(folder / f"{source}.wav", audio, RATE, subtype="FLOAT")


def parse_ica(path, wanted):
    """Read named track blocks from the team's ica.txt, preserving reference order."""
    lines = path.read_text().splitlines()
    result = {}
    for song in wanted:
        if lines.count(song) != 1:
            raise ValueError(f"Expected one ICA log entry for {song}")
        pos = lines.index(song) + 1
        for key, line in zip(("SDR", "SIR", "SAR"), lines[pos:pos+3]):
            m = re.fullmatch(rf"{key}_median=array\(\[([^\]]+)\]\)", line)
            if not m:
                raise ValueError(f"Invalid {key} for {song}")
            pair = [float(s) for s in m[1].split(",")]
            if len(pair) != 2 or not np.isfinite(pair).all():
                raise ValueError(f"Missing {key} score for {song}")
            result[song, key] = pair
    return result


def evaluate(args, out):
    from experiments.blocked_eval import score_sources

    names = split_names(args.manifest)
    dv, da, model = read_model(args.model)
    if set(model["train"]) & set(names["test"]):
        raise ValueError("Test tracks overlap the model training set")
    logged = parse_ica(args.ica_log, names["test"])
    rows = []
    for song in names["test"]:
        print(f"Separating full song: {song}", flush=True)
        folder = args.data / "test" / song
        song_info(folder)
        mix = mono(folder / "mixture.wav")
        estimates = np.asarray(separate(mix, dv, da, args.penalty))
        save_audio(out / song, estimates)
        ref = np.stack(references(folder))
        for i, score in enumerate(score_sources(mix, ref, estimates)):
            row = dict(song=song, source=score["source"])
            for key in ("SDR", "SIR", "SAR"):
                row[f"nmf_{key}"] = score[key]
                row[f"ica_{key}"] = logged[song, key][i]
                row[f"delta_{key}"] = score[key] - logged[song, key][i]
            row["valid_sdr_windows"] = score["valid_windows"]
            row["total_windows"] = score["total_windows"]
            row["nmf_si_sdr"] = score["SI_SDR"]
            row["mixture_si_sdr"] = score["mixture_SI_SDR"]
            rows.append(row)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--rank", type=int, default=16)
    fit.add_argument("--iterations", type=int, default=600)
    apply = commands.add_parser("separate")
    apply.add_argument("--mixture", type=Path, required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--ica-log", type=Path, default=ICA_LOG, help="Defaults to results/ica.txt")
    for cmd in (fit, score):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--manifest", type=Path, default=MANIFEST)
    for cmd in (apply, score):
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--penalty", type=float, default=0.)
    for cmd in (fit, apply, score):
        cmd.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.command == "train":
            if args.rank < 1 or args.iterations < 1 or args.model.exists():
                parser.error("Choose positive training parameters and a new model path")
            train(args.data, args.manifest, args.model, args.rank, args.iterations)
        else:
            if args.out.exists() or not np.isfinite(args.penalty) or args.penalty < 0:
                parser.error("Choose a new output directory and finite nonnegative penalty")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.out.parent) as temp:
                stage = Path(temp)/"results"
                if args.command == "separate":
                    dv, da, _ = read_model(args.model)
                    save_audio(stage, separate(mono(args.mixture), dv, da, args.penalty))
                else:
                    stage.mkdir()
                    evaluate(args, stage)
                stage.rename(args.out)


if __name__ == "__main__":
    main()
