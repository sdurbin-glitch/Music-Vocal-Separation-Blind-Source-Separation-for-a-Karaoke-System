"""Supervised NMF dictionaries, separation and SI-SDR."""
import numpy as np
from scipy import signal
from sklearn.decomposition import NMF

RATE, FFT, HOP = 44100, 2048, 512
SOURCES = ("vocals", "accompaniment")
EPS = 1e-10


def stft(y, sample_rate=RATE):
    return signal.stft(y, fs=sample_rate, nperseg=FFT, noverlap=FFT-HOP)[2]


def istft(z, length, sample_rate=RATE):
    return signal.istft(z, fs=sample_rate, nperseg=FFT, noverlap=FFT-HOP)[1][:length]


def sample_training_frames(clips, rng, count, sample_rate, threshold):
    """Sample non-silent spectral frames from one source of one training song."""
    magnitude = np.concatenate([abs(stft(clip, sample_rate)) for clip in clips], axis=1)
    active = np.flatnonzero(np.linalg.norm(magnitude, axis=0) > threshold)
    if not active.size:
        raise ValueError("No active frames in training clips")
    chosen = rng.choice(active, min(count, active.size), replace=False)
    return magnitude[:, chosen]


def learn_dictionary(magnitudes, rank, seed, iterations):
    frames = np.concatenate(magnitudes, axis=1).T
    model = NMF(n_components=rank, init='nndsvda', solver='mu',
                beta_loss='frobenius', max_iter=iterations, random_state=seed)
    model.fit_transform(frames)
    d = model.components_.T
    norms = np.linalg.norm(d, axis=0)
    if np.any(norms < EPS):
        raise ValueError('A dictionary atom is empty; use different training clips/rank.')
    return d/norms, int(model.n_iter_)


def separate(x, dv, da, penalty=0., iterations=200, sample_rate=RATE, diagnostics=None):
    """Fixed unit-L2 dictionaries; minimize .5||V-DH||_F^2+lambda*sum(H)."""
    z = stft(x, sample_rate)
    magnitude = np.abs(z)
    d = np.concatenate([dv, da], axis=1)
    gram = d.T @ d
    initial = max(float(magnitude.mean()), EPS)
    mask = np.empty_like(magnitude)
    effective_atoms = 0.
    active_frames = 0
    # Each frame has independent activations, so full songs can be processed in blocks.
    for start in range(0, z.shape[1], 1024):
        part = slice(start, start + 1024)
        numerator = d.T @ magnitude[:, part]
        h = np.full_like(numerator, initial)
        for _ in range(iterations):
            h *= numerator / (gram @ h + penalty + EPS)

        vocal_power = (dv @ h[:dv.shape[1]]) ** 2
        accompaniment_power = (da @ h[dv.shape[1]:]) ** 2
        total = vocal_power + accompaniment_power
        mask[:, part] = np.divide(vocal_power, total, out=np.full_like(total, .5), where=total > EPS)

        if diagnostics is not None:
            power = (h*h).sum(axis=0)
            active = power > 1e-16
            counts = h[:, active].sum(axis=0)**2 / power[active]
            effective_atoms += counts.sum(dtype=np.float64)
            active_frames += int(active.sum())

    if diagnostics is not None:
        diagnostics["effective_atoms"] = effective_atoms / active_frames if active_frames else None
        diagnostics["active_frames"] = active_frames
    return istft(mask*z, len(x), sample_rate), istft((1-mask)*z, len(x), sample_rate)


def si_sdr(reference, estimate):
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = reference-reference.mean()
    estimate = estimate-estimate.mean()
    energy = float(reference @ reference)
    if energy < EPS or float(estimate @ estimate) < EPS:
        return None
    target = (estimate @ reference)/energy * reference
    return float(10*np.log10((float(target @ target)+EPS) /
                            (float((estimate-target) @ (estimate-target))+EPS)))
