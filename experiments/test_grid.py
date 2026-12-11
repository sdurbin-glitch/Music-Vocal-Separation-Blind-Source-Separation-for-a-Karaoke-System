"""Evaluate the same K/L1 grid on the 50 test songs after model selection."""
import argparse
import hashlib
import json

from threadpoolctl import threadpool_limits

from data.paths import CACHE, DATA, RESULTS
from methods.supervised_nmf.final_nmf import mono, references
from .quantitative import SPLIT, atomic_json
from .select_nmf import GRID, load_models, score_setting, write_grid_tables


def main():
    choice = json.loads((RESULTS / "selection.json").read_text())
    if hashlib.sha256((RESULTS / choice["model"]).read_bytes()).hexdigest() != choice["sha256"]:
        raise ValueError("The selected dictionary has changed")
    models = load_models()
    rows = []
    for song in SPLIT["test"]:
        path = CACHE / "test_grid" / (song + ".json")
        if not path.exists():
            folder = DATA / "test" / song
            mix = mono(folder / "mixture.wav")
            refs = references(folder)
            scores = [score_setting(song, mix, refs, models[k], k, penalty) for k, penalty in GRID]
            atomic_json(path, scores)
            print(f"Scored all nine settings | {song}", flush=True)
        rows.extend(json.loads(path.read_text()))
    write_grid_tables(rows, "test")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(limits=1):
        main()
