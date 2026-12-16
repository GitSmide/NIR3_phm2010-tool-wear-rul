"""Install the pinned application environment locally. Uses only Python stdlib."""
from pathlib import Path
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PY = ENV / "Scripts/python.exe"
MARKER = ROOT / "ENVIRONMENT_OK"
spec = json.loads((ROOT / "environment.json").read_text(encoding="utf-8"))

def run(*args):
    print(">", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)

def main():
    required = tuple(spec["python"])
    if sys.version_info[:2] != required or struct.calcsize("P")*8 != spec["bits"] or platform.machine().lower() != spec["machine"]:
        print(f"Required: Python {required[0]}.{required[1]} ({spec['bits']}-bit, {spec['machine']})")
        print("Install a matching Python from https://www.python.org/downloads/ and rerun setup.bat.")
        return 1
    print("ToolWear Monitor: local environment installation")
    print("Python dependencies will be downloaded from PyPI and the official PyTorch CPU repository.")
    print("No changes to global Python or other projects.")
    print("Internet access and free disk space are required.")
    try:
        answer=input("Install or repair missing components? [y/N]: ").strip().lower()
    except EOFError:
        answer=""
    if answer not in ("y","yes","д","да"):
        print("Installation cancelled.")
        return 2
    MARKER.unlink(missing_ok=True)
    if not PY.exists():
        if ENV.exists():
            print("Incomplete .venv found. Rename or remove only that folder and run setup again.")
            return 1
        print("Creating an isolated .venv ...",flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    else:
        try:
            run(PY, "-c", "import sys; assert sys.prefix != sys.base_prefix; assert sys.version_info[:2]==" + repr(required))
        except (OSError, subprocess.CalledProcessError):
            print("This .venv is not usable. Rename or remove only .venv and rerun setup.")
            return 1
    try:
        # Keep the trained model's PyTorch version, but choose the CPU wheel.
        # The CUDA build is deliberately not installed.
        run(PY,"-m","pip","install","--disable-pip-version-check","--index-url",
            "https://download.pytorch.org/whl/cpu","--only-binary=:all:","--no-deps",
            "torch=="+spec["torch_cpu_version"]+"+cpu")
        run(PY,"-m","pip","install","--disable-pip-version-check",
            "-r",ROOT/"requirements.txt")
        run(PY,"-m","pip","check")
        run(PY,ROOT/"check_portable.py")
    except (OSError,subprocess.CalledProcessError) as exc:
        print("Installation failed:",exc)
        print("Do not switch to arbitrary package versions. Check Internet access and the required Python version.")
        print("Run setup.bat again after resolving the error; installed files will be reused.")
        return 1
    MARKER.write_text("READY\n",encoding="utf-8")
    print("SETUP OK. Start ToolWearMonitor.exe or start.bat.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
