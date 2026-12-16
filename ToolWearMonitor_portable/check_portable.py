from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    raise RuntimeError("Run check.bat using the application environment")
import streamlit, numpy as np, pandas, scipy, sklearn, joblib, torch
from src import final_training, tcn_final, svr_final
import engine
print("Python:", sys.version)
print("Streamlit:", streamlit.__version__, "PyTorch:", torch.__version__)
import json
import importlib.metadata as md
spec = json.loads((ROOT / "environment.json").read_text(encoding="utf-8"))
if torch.version.cuda is not None:
    raise RuntimeError("Expected CPU-only PyTorch")
if md.version("torch").split("+")[0] != spec["torch_cpu_version"]:
    raise RuntimeError("PyTorch version mismatch")
conf = engine.config()
svr = joblib.load(ROOT / "models/svr.joblib")
pred = svr.predict(np.zeros((1, len(conf["base_columns"]))))
assert np.isfinite(pred).all()
for seed in conf["tcn_seeds"]:
    state = torch.load(ROOT / "models" / f"tcn_{seed}.pt", map_location="cpu", weights_only=False)
    model = tcn_final.model_for(state["config"]).cpu().eval()
    model.load_state_dict(state["state_dict"])
    key = state["config"]["key"]
    shape = (1, 8, 7, 2048) if key == "local" else (1, 7, int(key))
    with torch.inference_mode():
        prediction = model(torch.zeros(shape), torch.zeros((1, len(conf["extended_columns"]))))
        assert torch.isfinite(prediction).all()
    del model, state
print("SVR and all TCN checkpoints loaded and executed on CPU.")
subprocess.run([sys.executable, str(ROOT / "test_release.py")], cwd=ROOT, check=True)
print("ENVIRONMENT CHECK OK")
