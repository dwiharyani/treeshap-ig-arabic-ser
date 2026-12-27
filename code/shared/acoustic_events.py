"""Loudness change, pitch movement, spectral change and voicing transitions of a recording in 100 equal time bins."""

import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.signal import stft

EPS = 1e-12


def interpolate100(t, v, duration):
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    ok = np.isfinite(t) & np.isfinite(v)
    if ok.sum() == 0:
        return np.full(100, np.nan)
    grid = (np.arange(100) + 0.5) * duration / 100.0
    if ok.sum() == 1:
        return np.full(100, v[ok][0])
    return np.interp(grid, t[ok], v[ok], left=v[ok][0], right=v[ok][-1])


def interpolate_gapped100(t, v, duration, max_gap=0.045):
    """Preserve unvoiced gaps rather than inventing an F0 contour through them."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    ok = np.isfinite(t) & np.isfinite(v)
    grid = (np.arange(100) + 0.5) * duration / 100
    out = np.full(100, np.nan)
    if ok.sum() < 2:
        return out
    tv = t[ok]
    vv = v[ok]
    idx = np.searchsorted(tv, grid)
    for j, g in enumerate(grid):
        if idx[j] <= 0 or idx[j] >= len(tv):
            if np.min(np.abs(tv - g)) < max_gap:
                out[j] = vv[np.argmin(np.abs(tv - g))]
            continue
        k = idx[j]
        if tv[k] - tv[k - 1] <= max_gap:
            out[j] = vv[k - 1] + (vv[k] - vv[k - 1]) * (g - tv[k - 1]) / (tv[k] - tv[k - 1])
    return out


def sum100(x):
    x = np.asarray(x, np.float64)
    out = np.empty(100, float)
    for b in range(100):
        l = int(b * len(x) / 100)
        r = int((b + 1) * len(x) / 100)
        out[b] = x[l:r].sum()
    return out


def track_pitch(x, sr, frame_times, energy_db):
    """Simple normalized autocorrelation F0 (exploratory; not an eGeMAPS F0 track).

    Window 40 ms and 10 ms hop; 75–450 Hz; periodicity threshold 0.52,
    energy gate relative to upper 90th percentile. Reports missing F0 as NaN.
    """
    n = max(2, int(round(0.040 * sr)))
    nfft = next_fast_len(2 * n)
    half = n // 2
    lag_lo = max(2, int(np.ceil(sr / 450)))
    lag_hi = min(n - 3, int(np.floor(sr / 75)))
    f0 = np.full(len(frame_times), np.nan, float)
    confidence = np.zeros(len(frame_times), float)
    x = np.pad(np.asarray(x, float), (half + 1, half + 1), mode='reflect')
    gate = max(-80.0, float(np.quantile(energy_db, 0.9)) - 25.0)
    win = np.hanning(n)
    for j, t in enumerate(frame_times):
        if energy_db[j] < gate:
            continue
        center = int(round(t * sr)) + half + 1
        s = x[center - half : center - half + n]
        if len(s) != n:
            continue
        s = (s - s.mean()) * win
        var = np.dot(s, s)
        if var < 1e-8:
            continue
        a = irfft(rfft(s, nfft) * np.conjugate(rfft(s, nfft)), nfft)[:n]
        # biased ACF: use ratio relative to lag-zero and correct finite overlap
        corr = a[lag_lo : lag_hi + 1] / max(a[0], EPS)
        if corr.size == 0:
            continue
        p = int(corr.argmax()) + lag_lo
        conf = float(corr.max())
        confidence[j] = max(0, conf)
        if conf >= 0.52:
            f0[j] = sr / p
    return f0, confidence


def acoustic_tracks(x, sr):
    x = np.asarray(x, np.float64).ravel()
    duration = len(x) / sr
    _, tt, z = stft(x, fs=sr, window='hann', nperseg=400, noverlap=240, nfft=512, boundary=None, padded=False)
    if len(tt) < 7:
        raise ValueError('Audio too short for 10ms acoustic frames')
    mag = np.abs(z)
    power = mag**2
    freq = np.linspace(0, sr / 2, mag.shape[0])
    rms = np.sqrt(np.mean(power, axis=0) + EPS)
    energy_db = 20 * np.log10(rms + EPS)
    dt = np.median(np.diff(tt))
    loudness_change = np.abs(np.gradient(energy_db, dt))
    # Spectral shape change, normalized to suppress overall amplitude.
    lo = power[(freq >= 250) & (freq < 1200)].sum(axis=0) + EPS
    hi = power[(freq >= 1600) & (freq < 4500)].sum(axis=0) + EPS
    tilt = 10 * np.log10(hi / lo)
    spectral_tilt_change = np.abs(np.gradient(tilt, dt))
    norm = mag / (np.linalg.norm(mag, axis=0, keepdims=True) + EPS)
    flux = np.r_[0.0, np.linalg.norm(np.diff(norm, axis=1), axis=0)]

    # Both features relative-ranked on frames before combining.
    def robust_positive(y):
        y = np.nan_to_num(y, nan=0, posinf=0, neginf=0)
        return np.maximum(y, 0) / (np.quantile(y, 0.90) + EPS)

    spectral_change = robust_positive(flux) + robust_positive(spectral_tilt_change)
    f0, conf = track_pitch(x, sr, tt, energy_db)
    voiced = np.isfinite(f0)
    f0_semi = np.full_like(f0, np.nan)
    f0_semi[voiced] = 12 * np.log2(f0[voiced] / 100.0)
    pitch_move = np.full(len(tt), np.nan)
    for j in range(1, len(tt)):
        if voiced[j] and voiced[j - 1]:
            pitch_move[j] = abs(f0_semi[j] - f0_semi[j - 1])
    transitions = np.zeros(len(tt), float)
    crossings = np.flatnonzero(np.diff(voiced.astype(int)) != 0) + 1
    for j in crossings:
        l = max(0, j - 2)
        r = min(len(tt), j + 3)
        transitions[l:r] = np.maximum(transitions[l:r], 1.0 - np.abs(np.arange(l, r) - j) / 3.0)
    # Gate pitch valid if enough reliable voiced frames.
    pitch_valid = int(np.isfinite(pitch_move).sum()) >= max(8, int(0.08 * len(tt)))
    voice_valid = len(crossings) >= 2 and np.any(voiced) and np.any(~voiced)
    concept_series = {
        'Loudness change': interpolate100(tt, loudness_change, duration),
        'Pitch movement': interpolate_gapped100(tt, pitch_move, duration) if pitch_valid else np.full(100, np.nan),
        'Spectral change': interpolate100(tt, spectral_change, duration),
        'Voicing transition': interpolate100(tt, transitions, duration) if voice_valid else np.full(100, np.nan),
    }
    out = {
        'waveform_min': np.array([np.min(x[int(b * len(x) / 100) : int((b + 1) * len(x) / 100)]) for b in range(100)]),
        'waveform_max': np.array([np.max(x[int(b * len(x) / 100) : int((b + 1) * len(x) / 100)]) for b in range(100)]),
        'loudness_db': interpolate100(tt, energy_db, duration),
        'pitch_f0_hz': interpolate_gapped100(tt, f0, duration),
        'spectral_tilt_db': interpolate100(tt, tilt, duration),
        'voiced_confidence': interpolate100(tt, conf, duration),
    }
    qc = {
        'n_audio_samples': len(x),
        'duration_seconds': duration,
        'frame_count': len(tt),
        'voiced_frame_fraction': float(voiced.mean()),
        'pitch_valid_pairs': int(np.isfinite(pitch_move).sum()),
        'pitch_track_available': bool(pitch_valid),
        'voicing_transition_count': int(len(crossings)),
        'voicing_events_available': bool(voice_valid),
        'f0_median_hz': float(np.nanmedian(f0)) if np.any(voiced) else None,
    }
    return out, concept_series, qc


def events_and_null(mass, series, k=20):
    arr = np.asarray(series, np.float64)
    finite = np.isfinite(arr)
    if finite.sum() < k or (np.nanmax(arr) - np.nanmin(arr) < EPS):
        return (
            np.zeros(100, bool),
            dict(
                valid=False,
                observed_mass=None,
                shift_null_mean=None,
                ig_mass_excess=None,
                enrichment_ratio=None,
                circular_shift_p=None,
                event_bins=0,
            ),
            None,
        )
    score = np.where(finite, arr, -np.inf)
    rank = np.argsort(score, kind='stable')
    mask = np.zeros(100, bool)
    mask[rank[-k:]] = True
    obs = float(np.sum(mass[mask]))
    null = np.asarray([np.sum(mass[np.roll(mask, shift)]) for shift in range(1, 100)], float)
    mu = float(null.mean())
    return (
        mask,
        dict(
            valid=True,
            observed_mass=obs,
            shift_null_mean=mu,
            ig_mass_excess=obs - mu,
            enrichment_ratio=(obs / (mu + EPS)),
            circular_shift_p=(1 + int((null >= obs).sum())) / (len(null) + 1),
            event_bins=k,
        ),
        null,
    )
