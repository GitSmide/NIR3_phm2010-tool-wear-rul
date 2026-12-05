from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import detrend

from src.config import CHANNELS, DATA_RAW_DIR, FS


def load_wear_targets(tool: str, raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Загружает файл замеров износа (например, c1_wear.csv) и вычисляет VB_max.
    Ожидаемая структура в data/raw/: c1/c1_wear.csv или c1_wear.csv.
    """
    candidates = [
        raw_dir / tool / f"{tool}_wear.csv",
        raw_dir / f"{tool}_wear.csv",
    ]
    wear_path = next((p for p in candidates if p.exists()), None)
    if wear_path is None:
        raise FileNotFoundError(f"Не найден файл износа для {tool} в {raw_dir}")

    df = pd.read_csv(wear_path)
    # Приводим названия столбцов к нижнему регистру на случай разного оформления
    df.columns = [c.strip().lower() for c in df.columns]
    flute_cols = [c for c in df.columns if "flute" in c]
    if len(flute_cols) != 3:
        raise ValueError(f"Ожидалось 3 столбца износа зубьев, найдено: {df.columns.tolist()}")

    df["tool"] = tool
    df["cut"] = np.arange(1, len(df) + 1)
    df["VB_max"] = df[flute_cols].max(axis=1)
    return df[["tool", "cut", *flute_cols, "VB_max"]]


def load_cut_signal(tool: str, cut_idx: int, raw_dir: Path = DATA_RAW_DIR) -> np.ndarray:
    """
    Загружает сырой сигнал одного прохода (shape: [N_samples, 7]).
    """
    filename = f"c_{tool[1]}_{cut_idx:03d}.csv"
    candidates = [
        raw_dir / tool / tool / filename,
        raw_dir / tool / filename,
    ]
    file_path = next((p for p in candidates if p.exists()), None)
    if file_path is None:
        raise FileNotFoundError(f"Не найден файл прохода {filename} для {tool}")

    data = pd.read_csv(file_path, header=None, dtype=np.float32).values
    if data.shape[1] != len(CHANNELS):
        raise ValueError(f"Ожидалось {len(CHANNELS)} каналов, получено {data.shape[1]}")
    return data


def segment_steady_cutting(
    signal: np.ndarray,
    fs: int = FS,
    window_ms: float = 20.0,
    threshold_ratio: float = 0.25,
    margin_ratio: float = 0.10,
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Выделяет участок установившегося резания:
    1. Считает скользящую энергию суммарной силы резания (Fx, Fy, Fz).
    2. Находит границы активного резания выше порога threshold_ratio * max_energy.
    3. Дополнительно обрезает margin_ratio слева и справа (врезание и выход фрезы).
    """
    # Детрендинг сил для корректного расчета энергии
    forces = detrend(signal[:, :3], axis=0, type="constant")
    force_mag = np.linalg.norm(forces, axis=1)

    win = max(1, int(fs * window_ms / 1000.0))
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_mag = np.convolve(force_mag, kernel, mode="same")

    # Порог по 95-му перцентилю, чтобы не сбиваться на единичных пиках
    ref_level = np.percentile(smooth_mag, 95)
    active = np.where(smooth_mag > threshold_ratio * ref_level)[0]

    if len(active) < win * 2:
        # Фолбэк: берем центральные 60% сигнала
        n = len(signal)
        start, end = int(n * 0.2), int(n * 0.8)
    else:
        raw_start, raw_end = int(active[0]), int(active[-1])
        length = raw_end - raw_start
        margin = int(length * margin_ratio)
        start = raw_start + margin
        end = raw_end - margin

    segmented = signal[start:end].copy()
    # Убираем низкочастотный дрейф (кроме AE_rms, который уже является огибающей)
    segmented[:, :6] = detrend(segmented[:, :6], axis=0, type="linear")
    return segmented, (start, end)