"""SDR, SIR and SAR in non-overlapping one-second windows."""
import numpy as np
from museval.metrics import bss_eval

from methods.supervised_nmf.nmf import RATE, SOURCES, si_sdr


def scores(ref, est, rate, length=512):
    if ref.shape != est.shape or ref.ndim != 2 or len(ref) != 2 or ref.shape[1] == 0:
        raise ValueError("Expected two matching, nonempty mono sources")
    if not ref.any(axis=1).all() or not est.any(axis=1).all():
        return np.full((3, 2, max(1, ref.shape[1] // rate)), np.nan)
    sdr, _, sir, sar, _ = bss_eval(
        ref, est, window=rate, hop=rate, filters_len=length,
        framewise_filters=False, bsseval_sources_version=True, compute_permutation=False,
    )
    return np.stack((sdr, sir, sar))


def score_sources(mix, references, estimates):
    """Summarize each source across valid windows for one complete song."""
    sdr, sir, sar = scores(references, estimates, RATE)
    rows = []
    for i, source in enumerate(SOURCES):
        medians = [float(np.nanmedian(values[i])) for values in (sdr, sir, sar)]
        if not np.isfinite(medians).all():
            raise ValueError(f"Undefined BSS Eval median for {source}")
        rows.append(dict(source=source, SDR=medians[0], SIR=medians[1], SAR=medians[2],
                         SI_SDR=si_sdr(references[i], estimates[i]),
                         mixture_SI_SDR=si_sdr(references[i], mix),
                         valid_windows=int(np.isfinite(sdr[i]).sum()), total_windows=sdr.shape[1]))
    return rows
