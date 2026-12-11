"""Train source dictionaries and select K and L1 on five held-out songs."""
import hashlib
import json
from itertools import product
from statistics import median

from threadpoolctl import threadpool_limits

from data.paths import CACHE, DATA, MANIFEST, RESULTS
from methods.supervised_nmf.final_nmf import mono, read_model, references, train
from methods.supervised_nmf.nmf import separate, si_sdr
from .quantitative import SPLIT, atomic_json, csv_file

RANKS = (8, 16, 32)
PENALTIES = (0., .001, .01)
GRID = tuple(product(RANKS, PENALTIES))


def model_path(rank):
    return RESULTS / "models" / f"k{rank}.npz"


def load_models(fit=False):
    models = {}
    for rank in RANKS:
        path = model_path(rank)
        if fit and not path.exists():
            train(DATA, MANIFEST, path, rank)
        vocals, accompaniment, meta = read_model(path)
        if meta["train"] != SPLIT["train"] or meta["rank"] != rank:
            raise ValueError(f"Unexpected dictionary in {path}")
        models[rank] = (vocals, accompaniment)
    return models


def score_setting(song, mix, refs, model, rank, penalty):
    stats = {}
    estimates = separate(mix, *model, penalty=penalty, diagnostics=stats)
    vocals, accompaniment = [si_sdr(ref, est) for ref, est in zip(refs, estimates)]
    if None in (vocals, accompaniment, stats["effective_atoms"]):
        raise ValueError(f"Undefined grid score for {song}, K={rank}, L1={penalty}")
    return dict(song=song, K=rank, penalty=penalty, vocals_SI_SDR=vocals,
                accompaniment_SI_SDR=accompaniment, **stats)


def write_grid_tables(rows, split):
    summary = []
    for rank, penalty in GRID:
        group = [row for row in rows if row["K"] == rank and row["penalty"] == penalty]
        if len(group) != len(SPLIT[split]):
            raise ValueError(f"Incomplete {split} grid for K={rank}, penalty={penalty}")
        medians = {key: median(row[key] for row in group)
                   for key in ("vocals_SI_SDR", "accompaniment_SI_SDR", "effective_atoms")}
        summary.append(dict(K=rank, penalty=penalty, songs=len(group), **medians))
    detail_file, summary_file = {
        "validation": ("validation_by_song.csv", "validation_grid.csv"),
        "test": ("test_grid_by_song.csv", "test_grid_summary.csv"),
    }[split]
    csv_file(RESULTS / "tuning" / detail_file, rows)
    csv_file(RESULTS / "tuning" / summary_file, summary)
    return summary


def main():
    if set(SPLIT["validation"]) & set(SPLIT["train"] + SPLIT["test"]):
        raise ValueError("Validation leakage")
    models = load_models(fit=True)
    rows = []
    for song in SPLIT["validation"]:
        paths = {(k, penalty): CACHE / "validation" / f"k{k}-l{penalty}" / (song + ".json")
                 for k, penalty in GRID}
        missing = [setting for setting, path in paths.items() if not path.is_file()]
        if missing:
            folder = DATA / "train" / song
            mix = mono(folder / "mixture.wav")
            refs = references(folder)
            for k, penalty in missing:
                row = score_setting(song, mix, refs, models[k], k, penalty)
                atomic_json(paths[k, penalty], row)
        rows.extend(json.loads(path.read_text()) for path in paths.values())

    summary = write_grid_tables(rows, "validation")
    best = max(summary, key=lambda r: (r["accompaniment_SI_SDR"], r["vocals_SI_SDR"], -r["K"], -r["penalty"]))
    path = model_path(best["K"])
    atomic_json(RESULTS / "selection.json", {
        "K": best["K"], "lambda": best["penalty"], "model": path.relative_to(RESULTS).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ranking": "highest across-song median full-song accompaniment SI-SDR; then vocals SI-SDR; then smaller K and penalty",
        "training": SPLIT["train"], "validation": SPLIT["validation"], "grid": summary,
    })
    print("Frozen selection", best, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
