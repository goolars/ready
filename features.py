"""Brain feature extraction for resting eyes-closed EEG.

Works on: EDF/BDF (research, clinical), EEGLAB .set (LEMON), Muse CSV (Mind Monitor RAW_* columns).
Outputs: individual alpha frequency (IAF), aperiodic exponent/offset, relative band powers, quality flags.
"""
import re, sys, json
import numpy as np
import mne
from fooof import FOOOF

mne.set_log_level("ERROR")

POSTERIOR = ["O1", "O2", "Oz", "POz", "PO3", "PO4", "PO7", "PO8", "Pz", "P3", "P4",
             "TP9", "TP10"]  # TP9/TP10 = Muse's rear sensors
POSTERIOR_U = {c.upper() for c in POSTERIOR}
NOT_EEG = re.compile(r"ECG|EKG|EOG|EMG|RESP|PHOTIC|SPO2|PULSE|STATUS|TRIG|ANNOT|IBI|BURSTS|SUPPR")


class RecordingError(ValueError):
    """A problem with the recording that the person can fix; the message is shown to them."""


def site(name):
    """Electrode site from a channel label: 'EEG O1-REF', 'O1-A2', 'eeg_o1' -> 'O1'."""
    parts = [x for x in re.split(r"[-\s:/_.]+", name.upper().replace("EEG", " ")) if x]
    return parts[0] if parts else ""


def load(path):
    p = path.lower()
    if p.endswith(".set"):
        raw = mne.io.read_raw_eeglab(path, preload=True)
    elif p.endswith((".edf", ".bdf")):
        raw = mne.io.read_raw_edf(path, preload=True) if p.endswith(".edf") else mne.io.read_raw_bdf(path, preload=True)
    elif p.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.upper().startswith("RAW_")]
        if not cols:
            raise RecordingError("this CSV has no RAW_TP9/RAW_AF7/RAW_AF8/RAW_TP10 columns. Export raw EEG from the Mind Monitor app")
        data = df[cols].dropna().to_numpy().T * 1e-6  # Muse exports microvolts
        info = mne.create_info([c[4:] for c in cols], 256.0, "eeg")
        raw = mne.io.RawArray(data, info)
    else:
        raise RecordingError("Unsupported file type: use EDF, BDF, EEGLAB .set or Muse CSV")
    raw.pick("eeg", exclude="bads")
    return raw


def extract(path):
    raw = load(path)
    dur = raw.times[-1]
    if dur < 10:
        raise RecordingError("it is only a few seconds long. Record at least 90 seconds with your eyes closed")
    raw.filter(1.0, min(45.0, raw.info["sfreq"] / 2 - 1))
    # Alpha is strongest over the back of the head: use those sensors when the labels say where they are
    eeg = [c for c in raw.ch_names if not NOT_EEG.search(c.upper())] or raw.ch_names
    chans = [c for c in eeg if site(c) in POSTERIOR_U] or eeg
    psd = raw.compute_psd(method="welch", fmin=1, fmax=40, picks=chans,
                          n_fft=int(4 * raw.info["sfreq"]), n_overlap=int(2 * raw.info["sfreq"]))
    freqs, P = psd.freqs, psd.get_data()            # (n_ch, n_freq)
    spec = np.median(P, axis=0)                      # robust across channels

    fm = FOOOF(peak_width_limits=[1, 8], max_n_peaks=6, aperiodic_mode="fixed", verbose=False)
    fm.fit(freqs, spec, [2, 40])
    offset, exponent = fm.aperiodic_params_
    peaks = fm.peak_params_                          # rows: CF, PW, BW
    alpha = [pk for pk in peaks if 7 <= pk[0] <= 14]
    iaf = float(max(alpha, key=lambda pk: pk[1])[0]) if alpha else None
    alpha_pw = float(max(alpha, key=lambda pk: pk[1])[1]) if alpha else 0.0
    # Alpha centre of gravity: the power-weighted mean frequency of the alpha peak above the aperiodic fit, within
    # 2.5 Hz of the peak (Klimesch 1999; Corcoran et al. 2018). Twice as repeatable between recordings as the peak's
    # centre alone (analysis/RESULTS.md): retest SD 0.27 vs 0.47 Hz in 42 people recorded twice.
    cog = None
    if iaf:
        flat = fm.power_spectrum - fm._ap_fit
        m = (fm.freqs >= max(7.0, iaf - 2.5)) & (fm.freqs <= min(14.0, iaf + 2.5))
        w = np.clip(10 ** flat[m] - 1, 0, None)
        cog = float((fm.freqs[m] * w).sum() / w.sum()) if w.sum() > 0 else None

    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float(spec[m].sum())
    total = band(1, 40)
    out = {
        "file": path.split("/")[-1],
        "duration_s": round(float(dur), 1),
        "n_channels_used": len(chans),
        "iaf_hz": round(iaf, 2) if iaf else None,
        "alpha_cog_hz": round(cog, 2) if cog else None,
        "alpha_peak_power": round(alpha_pw, 3),
        "aperiodic_exponent": round(float(exponent), 3),
        "aperiodic_offset": round(float(offset), 3),
        "rel_theta": round(band(4, 8) / total, 4),
        "rel_alpha": round(band(8, 13) / total, 4),
        "rel_beta": round(band(13, 30) / total, 4),
        "fit_r2": round(float(fm.r_squared_), 3),
    }
    # Downsampled spectrum (2-30 Hz, 0.5 Hz steps) for the results chart
    keep = (freqs >= 2) & (freqs <= 30)
    hz, lp = freqs[keep], np.log10(spec[keep] + 1e-30)
    step = max(1, int(round(0.5 / (hz[1] - hz[0])))) if len(hz) > 1 else 1
    out["spectrum"] = {"hz": [round(float(x), 2) for x in hz[::step]], "log_power": [round(float(x), 3) for x in lp[::step]]}
    # Quality gate: refuse to profile a recording we can't read honestly
    problems = []
    if dur < 90: problems.append("recording shorter than 90 s")
    if iaf is None: problems.append("no clear alpha peak (eyes open, drowsy, or noisy signal?)")
    if fm.r_squared_ < 0.9: problems.append("spectrum fit poor (likely artifacts)")
    out["quality_ok"] = not problems
    out["quality_issues"] = problems
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(json.dumps(extract(f)))
