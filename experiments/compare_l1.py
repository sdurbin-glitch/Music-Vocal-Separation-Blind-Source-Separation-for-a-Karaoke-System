"""Compare artifact rejection and source isolation at the selected rank with and without L1."""
import argparse
import json
from statistics import median

from data.paths import RESULTS
from methods.supervised_nmf.final_nmf import SOURCES
from .quantitative import SPLIT, checkpoint, csv_file
from .run_benchmark import score_methods


def track_scores(song, method, rank, penalty):
    result = json.loads(checkpoint(method, song).read_text())
    if (result["details"]["K"], result["details"]["penalty"]) != (rank, penalty):
        raise ValueError(f"Unexpected configuration for {song} / {method}")
    return {
        row["source"]: dict(song=song, source=row["source"], K=rank, penalty=penalty,
                            **{key: row[key] for key in ("SDR", "SIR", "SAR", "SI_SDR")})
        for row in result["scores"]
    }


def compare(workers):
    selection = json.loads((RESULTS / "selection.json").read_text())
    rank, penalty = selection["K"], selection["lambda"]
    if penalty <= 0:
        raise ValueError("The L1 comparison needs a positive selected penalty")
    score_methods(["supervised_no_l1"], workers)

    tracks = []
    pairs = {source: [] for source in SOURCES}
    for song in SPLIT["test"]:
        baseline = track_scores(song, "supervised_no_l1", rank, 0.0)
        selected = track_scores(song, "supervised", rank, penalty)
        tracks.extend(baseline.values())
        tracks.extend(selected.values())
        for source in SOURCES:
            pairs[source].append((baseline[source], selected[source]))
    csv_file(RESULTS / "tuning" / "l1_bss_by_song.csv", tracks)

    summary = []
    for source, paired in pairs.items():
        for metric in ("SDR", "SIR", "SAR"):
            zero = [before[metric] for before, after in paired]
            chosen = [after[metric] for before, after in paired]
            gains = [y - x for x, y in zip(zero, chosen)]
            summary.append(dict(K=rank, penalty=penalty, source=source, metric=metric, songs=len(paired),
                                zero=median(zero), selected=median(chosen), paired_gain=median(gains),
                                songs_improved=sum(gain > 0 for gain in gains)))
    csv_file(RESULTS / "tuning" / "l1_bss_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    compare(parser.parse_args().workers)
