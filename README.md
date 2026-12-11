# Music Vocal Separation for a Karaoke System

Group 4 · Emma Bai, Seth Durbin, Andrew Zigerelli

We estimated vocals and accompaniment from music mixtures using supervised NMF and compared it with unsupervised NMF and stereo ICA on the same 50 MUSDB18-HQ test songs. We learned separate vocal and accompaniment dictionaries from 10 training songs. Five validation songs selected 8 atoms per source and an activation penalty of 0.01.

## Results

Each entry is the median across 50 songs, in dB. Higher is better. The original team ICA scores are in [ica.txt](results/ica.txt).

| Method | Vocal SDR | Vocal SIR | Vocal SAR | Accomp. SDR | Accomp. SIR | Accomp. SAR |
|---|---:|---:|---:|---:|---:|---:|
| ICA | −9.20 | −5.03 | −1.32 | 0.90 | 5.67 | 6.11 |
| Unsupervised NMF | −7.89 | −7.27 | **6.06** | 3.72 | 4.97 | 9.51 |
| Supervised NMF | **−0.23** | **4.52** | 2.32 | **7.91** | **10.83** | **10.71** |

[Excel comparison](results/MUSDB18-HQ%20comparison.xlsx) · [50-song summary](results/test50_summary.csv) · [Per-song scores](results/test50_tracks.csv) · [K and L1 experiments](results/tuning/)

## Listen

[Play SDRNR](demo/01-SDRNR.wav). Each segment uses the same 12 seconds of the song, with levels matched for playback.

| Time | Audio |
|---|---|
| 0:00–0:12 | Mixture |
| 0:13–0:25 | Supervised NMF accompaniment |
| 0:26–0:38 | Unsupervised NMF accompaniment |

## Run from the repository root

Install the dependencies with `python -m pip install -r requirements.txt`. The [selected model](results/models/k8.npz) is included. To separate a 44.1 kHz mixture and write `vocals.wav` and `accompaniment.wav`, choose a new output directory and run:

```bash
python -m methods.supervised_nmf.final_nmf separate \
  --model results/models/k8.npz --penalty 0.01 \
  --mixture path/to/mixture.wav --out results/cache/my-song
```

### Reproduce the experiments

The [split manifest](data/full_split.json) lists the 10 training, 5 validation and 50 test songs. Put the extracted dataset under `data/musdb18hq/{train,test}/`, or download those songs with the first command below. The experiment scripts write intermediate files under `results/cache/`.

```bash
python -m data.fetch_subset data/musdb18hq --manifest data/full_split.json
python -m experiments.select_nmf
python -m experiments.quantitative unsupervised --pilot
python -m experiments.run_benchmark --workers 2
python -m experiments.test_grid
python -m experiments.compare_l1
```

The published unsupervised run used NumPy on the three pilot songs and Apple Metal on the other 47. To reproduce that setup on an Apple GPU, install `mlx==0.32.5`. After scoring the three pilot songs, run `python -m methods.unsupervised_nmf.prepare_factors`, then `python -m experiments.run_benchmark --gpu-factors --workers 2`. Without precomputed factors the benchmark uses NumPy. The published main comparison reads the team's fixed ICA log.

To refit the selected dictionaries from the training stems, run:

```bash
python -m methods.supervised_nmf.final_nmf train --data data/musdb18hq \
  --rank 8 --model results/cache/retrained-k8.npz
```

The [three-song pilot](results/pilot/pilot3_summary.csv) used K = 16 and no activation penalty. After pilot scoring, `python -m experiments.compare_methods --pilot` rebuilds that comparison. To run the standalone baselines, use `python -m methods.unsupervised_nmf.NMF_baseline path/to/mixture.wav` or `python -m methods.ica --archive data/musdb18hq.zip`.

## Methods and evaluation

- [Supervised NMF](methods/supervised_nmf/) fixes the two learned dictionaries and fits their activations on a mono mixture. Squared-magnitude soft masks reconstruct each source using the mixture phase.
- [Unsupervised NMF](methods/unsupervised_nmf/) fits 20 components per mixture and groups them into six clusters. Clusters 2 and 3 form the vocal estimate.
- [ICA](methods/ica.py) takes the left and right channels as two observed mixtures. For scoring, the estimated components are matched to the vocal and accompaniment references.

Both NMF methods use a 2,048-sample Hann window. The hop is 256 samples for unsupervised NMF and 512 for supervised NMF. The vocal reference is the isolated vocal stem. The accompaniment reference sums drums, bass and other. SDR, SIR and SAR use one-second windows and a per-song median before the median across songs. Dictionary selection uses whole-song accompaniment SI-SDR on the validation set.

Dataset: [MUSDB18-HQ, Rafii et al. (2019)](https://doi.org/10.5281/zenodo.3338373).
