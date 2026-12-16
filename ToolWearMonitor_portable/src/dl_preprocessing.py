"""Full-pass signal representations for DL; reuses original segmentation."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.signal import resample, welch
from src.config import FS, CHANNELS, TOOLS, N_CUTS, DATA_RAW_DIR, DATA_PROCESSED_DIR, HARMONICS_HZ
from src.preprocessing import load_cut_signal, segment_steady_cutting, load_wear_targets

LENGTHS = (8192, 16384)
BAND_HALF_WIDTH = 15.0


def resample_segment(segment, length):
    """Fourier resampling, as in notebook 02; output [channels, time].

    Assumes periodic extension (possible edge artifacts). Frequencies above
    the new Nyquist limit are removed, not preserved by upsampling.
    """
    segment = np.asarray(segment)
    if segment.ndim != 2 or segment.shape[1] != len(CHANNELS):
        raise ValueError(f'Unexpected shape: {segment.shape}')
    if not 1 < length <= len(segment) or not np.isfinite(segment).all():
        raise ValueError('Invalid segment or requested length')
    return np.ascontiguousarray(resample(segment, length, axis=0).T, dtype=np.float32)


def band_power(signal, fs, center, half_width=BAND_HALF_WIDTH):
    """Welch band power per channel, input [channels, time]. NaN if unavailable."""
    if center + half_width >= fs / 2:
        return np.full(signal.shape[0], np.nan)
    n = min(signal.shape[-1], max(2, round(fs * 0.5)))
    f, p = welch(signal, fs=fs, nperseg=n, axis=-1, detrend='constant')
    mask = (f >= center-half_width) & (f <= center+half_width)
    return p[:, mask].sum(axis=-1) * (f[1]-f[0])


def build_dl_datasets(raw_dir=DATA_RAW_DIR, out_dir=DATA_PROCESSED_DIR,
                      lengths=LENGTHS, audit_cuts=(1, 150, 315), progress=None):
    """Build new datasets without modifying legacy artifacts. No fitted transforms."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    lengths = tuple(sorted(set(int(n) for n in lengths)))
    if not lengths or min(lengths) <= 1 or 2048 in lengths:
        raise ValueError('Use new lengths only; 2048 is reserved for legacy data')
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = pd.concat([load_wear_targets(t, raw_dir) for t in TOOLS], ignore_index=True)
    targets = targets.sort_values(['tool', 'cut']).reset_index(drop=True)
    expected = [(t, c) for t in sorted(TOOLS) for c in range(1, N_CUTS+1)]
    if list(zip(targets.tool, targets.cut)) != expected or not np.isfinite(targets.VB_max).all():
        raise ValueError('Unexpected wear labels or pass coverage')
    reference = pd.read_parquet(out_dir/'features_base.parquet').sort_values(['tool','cut'])
    if list(zip(reference.tool, reference.cut)) != expected or not np.allclose(reference.VB_max, targets.VB_max, rtol=0, atol=1e-4):
        raise ValueError('Labels differ from tabular dataset')
    arrays = {n: np.empty((len(targets),len(CHANNELS),n), np.float32) for n in lengths}
    metadata, audit = [], []
    iterator = targets.itertuples(index=False)
    if progress is not None:
        iterator = progress(iterator, total=len(targets), desc='DL preprocessing')
    for i, row in enumerate(iterator):
        raw = load_cut_signal(row.tool, int(row.cut), raw_dir)
        if not np.isfinite(raw).all():
            raise ValueError(f'Nonfinite raw signal: {row.tool}/{row.cut}')
        seg, (start,end) = segment_steady_cutting(raw)
        duration = len(seg)/FS
        metadata.append(dict(tool=row.tool, cut=row.cut, VB_max=row.VB_max,
                             start=start, end=end, n_raw=len(raw), n_segment=len(seg), duration_s=duration))
        for n in lengths:
            arrays[n][i] = resample_segment(seg,n)
        if row.cut in audit_cuts:
            representations = {2048:resample_segment(seg,2048), **{n: arrays[n][i] for n in lengths}}
            for f in HARMONICS_HZ:
                baseline = band_power(seg.T, FS, f)
                for n, x in representations.items():
                    power = band_power(x,n/duration,f)
                    for j,ch in enumerate(CHANNELS):
                        ratio = power[j]/baseline[j] if baseline[j] > 0 else np.nan
                        audit.append(dict(tool=row.tool,cut=row.cut,length=n,channel=ch,frequency_hz=f,
                                          fs_effective=n/duration,raw_power=baseline[j],resampled_power=power[j],power_ratio=ratio))
    meta = pd.DataFrame(metadata)
    for n,x in arrays.items():
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite output: {n}')
        dest = out_dir/f'dl_signals_{n}.npz'
        tmp = out_dir/f'dl_signals_{n}.tmp.npz'
        np.savez_compressed(tmp, X=x, tool=meta.tool.to_numpy(dtype='U8'),
                            cut=meta.cut.to_numpy(dtype=np.int32), VB_max=meta.VB_max.to_numpy(dtype=np.float32),
                            duration_s=meta.duration_s.to_numpy(), fs_effective=n/meta.duration_s.to_numpy(),
                            channels=np.asarray(CHANNELS,dtype='U16'))
        os.replace(tmp,dest)
    return meta, pd.DataFrame(audit)
