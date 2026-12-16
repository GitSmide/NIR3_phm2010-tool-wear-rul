import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from src.config import CHANNELS, FS, HARMONICS_HZ

EPS = 1e-8


def extract_base_features(signal: np.ndarray) -> dict[str, float]:
    """Базовый набор признаков (без доп. фич): mean, rms, std по 7 каналам."""
    feats: dict[str, float] = {}
    for idx, ch in enumerate(CHANNELS):
        x = signal[:, idx]
        feats[f"{ch}_mean"] = float(np.mean(x))
        feats[f"{ch}_rms"] = float(np.sqrt(np.mean(x ** 2)))
        feats[f"{ch}_std"] = float(np.std(x))
    return feats


def _harmonic_band_energy(
    freqs: np.ndarray,
    psd: np.ndarray,
    center_hz: float,
    half_width_hz: float = 15.0,
) -> float:
    """Интегральная энергия PSD в узкой полосе вокруг заданной гармоники."""
    mask = (freqs >= center_hz - half_width_hz) & (freqs <= center_hz + half_width_hz)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def extract_extended_features(signal: np.ndarray, fs: int = FS) -> dict[str, float]:
    """Расширенный набор признаков: базовые + форма сигнала + гармоники + отношения сил."""
    feats = extract_base_features(signal)

    # 1. Статистики формы сигнала и частотная область
    nperseg = min(4096, len(signal))
    for idx, ch in enumerate(CHANNELS):
        x = signal[:, idx]
        rms = feats[f"{ch}_rms"]
        peak = float(np.max(np.abs(x)))

        feats[f"{ch}_crest"] = peak / (rms + EPS)
        feats[f"{ch}_kurtosis"] = float(kurtosis(x, fisher=True))
        feats[f"{ch}_skew"] = float(skew(x))

        # Спектральные признаки (метод Уэлча)
        freqs, psd = welch(x, fs=fs, nperseg=nperseg)
        total_energy = float(np.trapezoid(psd, freqs)) + EPS
        feats[f"{ch}_spec_energy"] = total_energy

        for h_hz in HARMONICS_HZ:
            h_label = int(round(h_hz))
            h_energy = _harmonic_band_energy(freqs, psd, center_hz=h_hz)
            feats[f"{ch}_h{h_label}_energy"] = h_energy
            feats[f"{ch}_h{h_label}_ratio"] = h_energy / total_energy

    # 2. Физические отношения составляющих сил резания (через RMS)
    fx_rms = feats["Fx_rms"] + EPS
    fy_rms = feats["Fy_rms"]
    fz_rms = feats["Fz_rms"]

    feats["Fy_Fx_ratio"] = fy_rms / fx_rms
    feats["Fz_Fx_ratio"] = fz_rms / fx_rms
    feats["F_resultant_rms"] = float(np.sqrt(fx_rms ** 2 + fy_rms ** 2 + fz_rms ** 2))

    return feats