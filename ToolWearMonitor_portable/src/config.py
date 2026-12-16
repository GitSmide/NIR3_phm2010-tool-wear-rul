from pathlib import Path

# Корневая директория проекта (NIR3/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# Воспроизводимость
SEED = 1703

# Параметры датасета PHM 2010
FS = 50_000  # Частота дискретизации, Гц
TOOLS = ("c1", "c4", "c6")
N_CUTS = 315

CHANNELS = [
    "Fx", "Fy", "Fz",        # Силы резания (Н)
    "ax", "ay", "az",        # Вибрации (g)
    "AE_rms",                # Акустическая эмиссия (В)
]

FORCE_CHANNELS = ["Fx", "Fy", "Fz"]
VIB_CHANNELS = ["ax", "ay", "az"]
AE_CHANNELS = ["AE_rms"]

# Характерные частоты (шпиндель 10 400 об/мин, 3 зуба)
SPINDLE_FREQ = 10400 / 60.0       # ~173.33 Гц
TOOTH_PASS_FREQ = SPINDLE_FREQ * 3  # 520.0 Гц
HARMONICS_HZ = [SPINDLE_FREQ, TOOTH_PASS_FREQ, TOOTH_PASS_FREQ * 2]  # 173.3, 520, 1040 Гц

# Протокол валидации Leave-One-Tool-Out (LOTO)
LOTO_FOLDS = [
    {"fold": 1, "train": ("c4", "c6"), "test": "c1"},
    {"fold": 2, "train": ("c1", "c6"), "test": "c4"},
    {"fold": 3, "train": ("c1", "c4"), "test": "c6"},
]