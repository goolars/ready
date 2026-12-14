"""EEG features for every resting recording, from two pipelines, so they can be compared head to head.

app      exactly what Ready runs on an upload (features.extract): 1-45 Hz filter, Welch spectrum on the posterior
         sensors, median across sensors, one FOOOF fit, alpha peak = strongest peak in 7-14 Hz.
robust   the same building blocks with the steps the EEG methods literature adds for reliability:
         - 4 s epochs; epochs whose broadband power or peak-to-peak amplitude is an outlier (more than 3.5 robust SDs
           from the recording's median) are dropped, so blinks, movement and electrode pops do not shape the spectrum
         - noisy or flat sensors dropped the same way
         - a FOOOF fit per sensor; the alpha peak is taken per sensor and the median across sensors is reported, and a
           peak counts only if at least two sensors find one (in the spirit of Corcoran et al. 2018, restingIAF)
         - alpha centre of gravity (Klimesch): the power-weighted mean frequency of the aperiodic-removed spectrum in
           the individual alpha band
         Also reported: aperiodic exponent and offset, alpha peak power, theta/alpha/beta relative power.

Each recording is also analysed on its first 90 seconds, the shortest upload Ready accepts, to show what a short
home recording loses.

Usage: python eeg_features.py DATA_DIR /path/to/brainprofile   ->  DATA_DIR/derived/features.csv
"""
import sys, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
DATA, APP = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, APP)
import mne  # noqa: E402
from fooof import FOOOF  # noqa: E402
import features as app_features  # noqa: E402  (the app's own pipeline)

mne.set_log_level("ERROR")
POST = app_features.POSTERIOR_U
EPOCH_S, Z = 4.0, 3.5


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 or 1e-12
    return (x - med) / mad


def fit_peak(freqs, spec):
    fm = FOOOF(peak_width_limits=[1, 8], max_n_peaks=6, aperiodic_mode="fixed", verbose=False)
    fm.fit(freqs, spec, [2, 40])
    alpha = [pk for pk in fm.peak_params_ if 7 <= pk[0] <= 14]
    best = max(alpha, key=lambda pk: pk[1]) if alpha else None
    # alpha centre of gravity on the aperiodic-removed (flattened) spectrum, inside the individual alpha band
    flat = fm.power_spectrum - fm._ap_fit                        # log10 power above the aperiodic fit
    cog = None
    if best is not None and flat is not None:
        f = fm.freqs
        lo, hi = max(7.0, best[0] - 2.5), min(14.0, best[0] + 2.5)
        m = (f >= lo) & (f <= hi)
        w = np.clip(10 ** flat[m] - 1, 0, None)
        cog = float((f[m] * w).sum() / w.sum()) if w.sum() > 0 else None
    return {"iaf": float(best[0]) if best is not None else None, "alpha_pw": float(best[1]) if best is not None else 0.0,
            "cog": cog, "exponent": float(fm.aperiodic_params_[1]), "offset": float(fm.aperiodic_params_[0]),
            "r2": float(fm.r_squared_)}


def robust(raw):
    eeg = [c for c in raw.ch_names if not app_features.NOT_EEG.search(c.upper())] or raw.ch_names
    chans = [c for c in eeg if app_features.site(c) in POST] or eeg
    x = raw.copy().pick(chans).get_data()                         # (n_ch, n_times), volts
    sf = raw.info["sfreq"]
    n = int(EPOCH_S * sf)
    ep = np.stack([x[:, i:i + n] for i in range(0, x.shape[1] - n + 1, n)])  # (n_ep, n_ch, n)
    # drop flat or noisy sensors
    ch_pow = np.log(np.median(ep.var(axis=2), axis=0) + 1e-30)
    keep_ch = np.abs(robust_z(ch_pow)) < Z if len(chans) >= 4 else np.ones(len(chans), bool)
    ep = ep[:, keep_ch]
    # drop outlier epochs: broadband power or peak-to-peak
    pw = np.log(ep.var(axis=2).mean(axis=1) + 1e-30)
    p2p = np.log(np.ptp(ep, axis=2).max(axis=1) + 1e-30)
    keep_ep = (np.abs(robust_z(pw)) < Z) & (np.abs(robust_z(p2p)) < Z)
    ep = ep[keep_ep]
    freqs, P = None, []
    from scipy.signal import welch
    freqs, P = welch(ep, fs=sf, nperseg=n, noverlap=0, axis=2)   # one 4 s window per epoch
    P = P.mean(axis=0)                                            # (n_ch, n_freq), mean over clean epochs
    m = (freqs >= 1) & (freqs <= 40)
    freqs, P = freqs[m], P[:, m]
    per = [fit_peak(freqs, P[c]) for c in range(P.shape[0])]
    iafs = [p["iaf"] for p in per if p["iaf"] is not None]
    cogs = [p["cog"] for p in per if p["cog"] is not None]
    med = np.median(P, axis=0)
    whole = fit_peak(freqs, med)

    def band(lo, hi):
        b = (freqs >= lo) & (freqs < hi)
        return float(med[b].sum())
    tot = band(1, 40)
    return {"iaf": float(np.median(iafs)) if len(iafs) >= min(2, P.shape[0]) else None,
            "cog": float(np.median(cogs)) if len(cogs) >= min(2, P.shape[0]) else None,
            "iaf_medspec": whole["iaf"], "exponent": float(np.median([p["exponent"] for p in per])),
            "offset": float(np.median([p["offset"] for p in per])), "alpha_pw": whole["alpha_pw"],
            "rel_theta": band(4, 8) / tot, "rel_alpha": band(8, 13) / tot, "rel_beta": band(13, 30) / tot,
            "r2": whole["r2"], "n_ch": int(P.shape[0]), "epochs_kept": int(keep_ep.sum()), "epochs": int(len(keep_ep))}


def one(path, dataset, subject, session):
    out = {"dataset": dataset, "subject": subject, "session": session}
    try:
        a = app_features.extract(str(path))
        out.update({"app_iaf": a["iaf_hz"], "app_cog": a.get("alpha_cog_hz"), "app_exponent": a["aperiodic_exponent"], "app_offset": a["aperiodic_offset"],
                    "app_alpha_pw": a["alpha_peak_power"], "app_rel_theta": a["rel_theta"], "app_rel_alpha": a["rel_alpha"],
                    "app_rel_beta": a["rel_beta"], "app_r2": a["fit_r2"], "app_quality_ok": a["quality_ok"],
                    "duration_s": a["duration_s"]})
        raw = app_features.load(str(path))
        raw.filter(1.0, min(45.0, raw.info["sfreq"] / 2 - 1))
        if raw.info["sfreq"] > 260:
            raw.resample(250)
        out.update({f"rob_{k}": v for k, v in robust(raw).items()})
        short = raw.copy().crop(0, min(90.0, raw.times[-1]))
        out.update({f"rob90_{k}": v for k, v in robust(short).items() if k in ("iaf", "cog", "exponent", "alpha_pw")})
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


if __name__ == "__main__":
    jobs = []
    for f in sorted((DATA / "lemon/eeg").glob("*_EC.set")):
        jobs.append((f, "lemon", f.name.split("_")[0], "t1"))
    for f in sorted((DATA / "srm").glob("sub-*/ses-*/eeg/*task-resteyesc_eeg.edf")):
        jobs.append((f, "srm", f.name.split("_")[0], re.search(r"ses-(t\d)", f.name).group(1)))
    print(len(jobs), "recordings", flush=True)
    rows = Parallel(n_jobs=-2, verbose=5)(delayed(one)(*j) for j in jobs)
    out = DATA / "derived"; out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "features.csv", index=False)
    print("wrote", out / "features.csv")
