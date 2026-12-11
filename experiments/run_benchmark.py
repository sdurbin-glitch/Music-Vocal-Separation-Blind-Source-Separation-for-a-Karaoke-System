"""Score the test songs and export the comparison tables."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

from data.paths import CACHE, DATA, RESULTS
from .compare_methods import comparison
from .quantitative import PILOT, SPLIT, checkpoint, run_track, require_file


def score(job):
    with threadpool_limits(limits=2):
        run_track(*job)


def score_methods(methods, workers, use_cache=False):
    jobs = [(method, song) for song in SPLIT["test"] for method in methods
            if not checkpoint(method, song).is_file()]
    for method, song in jobs:
        require_file(DATA / "test" / song / "mixture.wav")
        if use_cache and method == "unsupervised" and song not in PILOT:
            require_file(CACHE / "factors" / (song + ".npz"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(score, jobs))


def main(use_cache, workers):
    require_file(RESULTS / "selection.json")
    score_methods(("unsupervised", "supervised"), workers, use_cache)
    comparison()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-factors", action="store_true", help="Require precomputed factors from prepare_factors.py")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    main(args.gpu_factors, args.workers)
