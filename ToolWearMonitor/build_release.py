"""Build a lightweight ToolWear Monitor release; dependencies are installed on first setup."""
from __future__ import annotations
import argparse, importlib.metadata as md, json, os, platform, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT_PACKAGES = ('streamlit', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'torch', 'pyarrow', 'optuna', 'packaging')
README = '# ToolWear Monitor — переносимая версия\n\n## Первый запуск\n\n1. Установите Python версии, указанной в файле environment.json (64-разрядный Windows; используйте официальный сайт python.org). Для сборки требуется та же основная и младшая версия Python, что применялась при обучении.\n2. Запустите setup.bat и согласитесь загрузить зависимости. Интернет необходим только при установке или обновлении окружения. Скрипт создаст отдельную папку .venv внутри приложения, установит закреплённые версии зависимостей и CPU-версию PyTorch, затем проверит модели.\n3. После сообщения SETUP OK запустите ToolWearMonitor.exe либо start.bat. При отсутствии окружения они предложат запустить установку.\n4. Для завершения работы закройте окно консоли или нажмите Ctrl+C.\n\nНа компьютере-получателе не нужны PyCharm и Jupyter. Первая установка требует Python и свободного места для библиотек. Для переноса на другой компьютер копируйте приложение без .venv и ENVIRONMENT_OK, затем запускайте setup.bat заново. Не переносите готовую виртуальную среду.\n\n## Работа с приложением\n\n1. Выберите одну из шести фрез или «Загрузить свою фрезу».\n2. Укажите количество уже выполненных проходов. Для встроенных фрез это просмотр архивных данных на выбранном проходе, а не подключение к станку.\n3. Посмотрите оценку износа, прогноз оставшегося ресурса и графики. Предельный износ отмечен красным пунктиром.\n4. Для размеченных фрез C1, C4 и C6 можно включить галочку «Показать фактический износ (разметка)».\n5. Рядом с графиками укажите количество последних проходов для отображения. Например, на проходе 250 при выборе 30 будут отображены проходы 221–250; исходный расчёт использует все 250 проходов. Выбранное число последних проходов сохраняется при смене текущего прохода и модели. Кнопка «Сбросить масштаб» возвращает отображение всех выполненных проходов.\n6. Внизу страницы можно выбрать гибрид, SVR или TCN. Гибрид — рекомендуемый вариант; алгоритм прогноза ресурса оптимизировался для него.\n\nДля своей фрезы загрузите CSV без заголовков, семь каналов в порядке PHM 2010 (50 кГц). Имена заканчиваются номером прохода, например c_7_001.csv. Нужна последовательность без пропусков, начиная с первого прохода. Нажмите «Рассчитать состояние». Расчёт выполняется на CPU, без ручной настройки гиперпараметров.\n\nВстроенные фрезы используют сохранённые прогнозы компонентных моделей. Гибрид и ресурс пересчитываются по доступным проходам. Для новых сигналов работает реальный расчёт SVR и TCN. Видеокарта не требуется.\n\n## Проверка\n\nПосле установки двойной щелчок по check.bat проверит зависимости, загрузку моделей, прогнозы шести фрез и исторические данные. При проблеме пришлите вывод консоли. Если Windows сообщает об отсутствии системных библиотек Microsoft Visual C++, потребуется соответствующий системный компонент. EXE не подписан цифровой подписью.\n\n## Состав\n\n- app.py, engine.py, launch.py — интерфейс, расчёты и запуск;\n- models — сохранённые модели и параметры;\n- data — компактные прогнозы шести фрез и историческая LOTO;\n- src — необходимые исходные модули проекта;\n- setup.bat и setup_env.py — установка окружения;\n- requirements.txt и environment.json — требования к версиям;\n- .venv — локальное окружение, создаётся после скачивания приложения;\n- requirements-lock.txt — исходные версии исследовательского окружения.\n\nТяжёлые исходные сигналы и массивы *_inputs.npz не включены. Встроенные c1, c4, c6 использовались для итогового обучения. c2, c3, c5 не имеют доступной разметки. Историческая LOTO — исследовательская оценка, а не новый независимый тест. Порог 150 мкм фиксирован.\n\nНе заменяйте поставляемые файлы моделей неизвестными файлами: форматы joblib и PyTorch предназначены для доверенных артефактов.\n'
LAUNCH = '"""Start the local Streamlit app using the bundled interpreter."""\nimport os\nfrom pathlib import Path\nimport socket\nimport sys\n\nROOT = Path(__file__).resolve().parent\nos.chdir(ROOT)\n\ndef main():\n    from streamlit.web import cli\n    with socket.socket() as sock:\n        sock.bind(("127.0.0.1", 0))\n        port = sock.getsockname()[1]\n    sys.argv = [\n        "streamlit", "run", str(ROOT / "app.py"),\n        "--server.address", "127.0.0.1",\n        "--server.port", str(port),\n        "--server.headless", "false",\n        "--browser.gatherUsageStats", "false",\n        "--server.fileWatcherType", "none",\n    ]\n    print(f"ToolWear Monitor: http://127.0.0.1:{port}", flush=True)\n    cli.main()\n\nif __name__ == "__main__":\n    main()\n'
CHECK = 'from pathlib import Path\nimport subprocess\nimport sys\n\nROOT = Path(__file__).resolve().parent\nif Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():\n    raise RuntimeError("Run check.bat using the application environment")\nimport streamlit, numpy as np, pandas, scipy, sklearn, joblib, torch\nfrom src import final_training, tcn_final, svr_final\nimport engine\nprint("Python:", sys.version)\nprint("Streamlit:", streamlit.__version__, "PyTorch:", torch.__version__)\nimport json\nimport importlib.metadata as md\nspec = json.loads((ROOT / "environment.json").read_text(encoding="utf-8"))\nif torch.version.cuda is not None:\n    raise RuntimeError("Expected CPU-only PyTorch")\nif md.version("torch").split("+")[0] != spec["torch_cpu_version"]:\n    raise RuntimeError("PyTorch version mismatch")\nconf = engine.config()\nsvr = joblib.load(ROOT / "models/svr.joblib")\npred = svr.predict(np.zeros((1, len(conf["base_columns"]))))\nassert np.isfinite(pred).all()\nfor seed in conf["tcn_seeds"]:\n    state = torch.load(ROOT / "models" / f"tcn_{seed}.pt", map_location="cpu", weights_only=False)\n    model = tcn_final.model_for(state["config"]).cpu().eval()\n    model.load_state_dict(state["state_dict"])\n    key = state["config"]["key"]\n    shape = (1, 8, 7, 2048) if key == "local" else (1, 7, int(key))\n    with torch.inference_mode():\n        prediction = model(torch.zeros(shape), torch.zeros((1, len(conf["extended_columns"]))))\n        assert torch.isfinite(prediction).all()\n    del model, state\nprint("SVR and all TCN checkpoints loaded and executed on CPU.")\nsubprocess.run([sys.executable, str(ROOT / "test_release.py")], cwd=ROOT, check=True)\nprint("ENVIRONMENT CHECK OK")\n'
START_BAT = '@echo off\nsetlocal\ncd /d "%~dp0"\nif not exist ".venv\\Scripts\\python.exe" goto setup\nif not exist "ENVIRONMENT_OK" goto setup\ngoto launch\n:setup\ncall "%~dp0setup.bat"\nif errorlevel 1 exit /b 1\n:launch\nif not exist "ENVIRONMENT_OK" exit /b 1\n".venv\\Scripts\\python.exe" "%~dp0launch.py"\nif errorlevel 1 pause\n'
CHECK_BAT = '@echo off\ncd /d "%~dp0"\nif not exist ".venv\\Scripts\\python.exe" (\n  echo Run setup.bat first.\n  pause\n  exit /b 1\n)\n".venv\\Scripts\\python.exe" "%~dp0check_portable.py"\nif errorlevel 1 (\n  echo CHECK FAILED\n) else (\n  echo CHECK OK\n)\npause\n'
SETUP_BAT = '@echo off\nsetlocal\ncd /d "%~dp0"\npy -{version} -c "import sys; assert sys.version_info[:2]==({major},{minor})" >nul 2>&1\nif not errorlevel 1 (\n  py -{version} "%~dp0setup_env.py"\n  goto finished\n)\npython -c "import sys; assert sys.version_info[:2]==({major},{minor})" >nul 2>&1\nif errorlevel 1 goto missing\npython "%~dp0setup_env.py"\n:finished\nset "RESULT=%ERRORLEVEL%"\nif not "%RESULT%"=="0" pause\nexit /b %RESULT%\n:missing\necho Python {version} is required. Install it from https://www.python.org/downloads/\npause\nexit /b 1\n'
CS_LAUNCHER = '\nusing System;\nusing System.Diagnostics;\nusing System.IO;\nusing System.Windows.Forms;\nstatic class Launcher {\n    [STAThread]\n    static void Main() {\n        string root = AppDomain.CurrentDomain.BaseDirectory;\n        try {\n            if (!File.Exists(Path.Combine(root,"start.bat")))\n                throw new FileNotFoundException("Missing start.bat.");\n            var info = new ProcessStartInfo("cmd.exe", "/d /c start.bat");\n            info.WorkingDirectory = root;\n            info.UseShellExecute = false;\n            info.CreateNoWindow = false;\n            using (var child=Process.Start(info)) { if(child!=null) child.WaitForExit(); }\n        } catch(Exception ex) { MessageBox.Show(ex.Message, "ToolWear Monitor"); }\n    }\n}\n'
SETUP_ENV = '"""Install the pinned application environment locally. Uses only Python stdlib."""\nfrom pathlib import Path\nimport hashlib\nimport json\nimport os\nimport platform\nimport struct\nimport subprocess\nimport sys\nimport venv\n\nROOT = Path(__file__).resolve().parent\nENV = ROOT / ".venv"\nPY = ENV / "Scripts/python.exe"\nMARKER = ROOT / "ENVIRONMENT_OK"\nspec = json.loads((ROOT / "environment.json").read_text(encoding="utf-8"))\n\ndef run(*args):\n    print(">", " ".join(str(a) for a in args), flush=True)\n    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)\n\ndef main():\n    required = tuple(spec["python"])\n    if sys.version_info[:2] != required or struct.calcsize("P")*8 != spec["bits"] or platform.machine().lower() != spec["machine"]:\n        print(f"Required: Python {required[0]}.{required[1]} ({spec[\'bits\']}-bit, {spec[\'machine\']})")\n        print("Install a matching Python from https://www.python.org/downloads/ and rerun setup.bat.")\n        return 1\n    print("ToolWear Monitor: local environment installation")\n    print("Python dependencies will be downloaded from PyPI and the official PyTorch CPU repository.")\n    print("No changes to global Python or other projects.")\n    print("Internet access and free disk space are required.")\n    try:\n        answer=input("Install or repair missing components? [y/N]: ").strip().lower()\n    except EOFError:\n        answer=""\n    if answer not in ("y","yes","д","да"):\n        print("Installation cancelled.")\n        return 2\n    MARKER.unlink(missing_ok=True)\n    if not PY.exists():\n        if ENV.exists():\n            print("Incomplete .venv found. Rename or remove only that folder and run setup again.")\n            return 1\n        print("Creating an isolated .venv ...",flush=True)\n        venv.EnvBuilder(with_pip=True).create(ENV)\n    else:\n        try:\n            run(PY, "-c", "import sys; assert sys.prefix != sys.base_prefix; assert sys.version_info[:2]==" + repr(required))\n        except (OSError, subprocess.CalledProcessError):\n            print("This .venv is not usable. Rename or remove only .venv and rerun setup.")\n            return 1\n    try:\n        # Keep the trained model\'s PyTorch version, but choose the CPU wheel.\n        # The CUDA build is deliberately not installed.\n        run(PY,"-m","pip","install","--disable-pip-version-check","--index-url",\n            "https://download.pytorch.org/whl/cpu","--only-binary=:all:","--no-deps",\n            "torch=="+spec["torch_cpu_version"]+"+cpu")\n        run(PY,"-m","pip","install","--disable-pip-version-check",\n            "-r",ROOT/"requirements.txt")\n        run(PY,"-m","pip","check")\n        run(PY,ROOT/"check_portable.py")\n    except (OSError,subprocess.CalledProcessError) as exc:\n        print("Installation failed:",exc)\n        print("Do not switch to arbitrary package versions. Check Internet access and the required Python version.")\n        print("Run setup.bat again after resolving the error; installed files will be reused.")\n        return 1\n    MARKER.write_text("READY\\n",encoding="utf-8")\n    print("SETUP OK. Start ToolWearMonitor.exe or start.bat.")\n    return 0\n\nif __name__=="__main__":\n    raise SystemExit(main())\n'

def write(path: Path, s: str, *, bat=False):
    path.write_text(s, encoding="utf-8", newline="\r\n" if bat else "\n")

def dependency_closure():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    todo = list(ROOT_PACKAGES)
    found = {}
    while todo:
        requested = todo.pop()
        key = canonicalize_name(requested)
        if key in found:
            continue
        try:
            dist = md.distribution(requested)
        except md.PackageNotFoundError as ex:
            raise RuntimeError(
                f"Missing dependency {requested}. Install it in the NIR environment first."
            ) from ex
        found[key] = dist
        for line in dist.requires or ():
            req = Requirement(line)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                todo.append(req.name)
    return found

def make_exe(dst: Path):
    windows = Path(os.environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windows / "Microsoft.NET/Framework64/v4.0.30319/csc.exe",
        windows / "Microsoft.NET/Framework/v4.0.30319/csc.exe",
    ]
    compiler = next((p for p in candidates if p.is_file()), None)
    if compiler is None:
        print("Standard C# compiler not found; start.bat remains available.")
        return
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "Launcher.cs"
        write(src, CS_LAUNCHER)
        result = subprocess.run([
            str(compiler), "/nologo", "/target:winexe",
            "/reference:System.Windows.Forms.dll",
            f"/out:{dst / 'ToolWearMonitor.exe'}", str(src)
        ])
        if result.returncode:
            print("EXE compilation failed; start.bat remains available.")

def copy_app(project: Path, dst: Path):
    data = project / "results/final_training"
    for marker in ("TRAINING_OK", "EXPORT_OK"):
        if not (data / marker).is_file():
            raise RuntimeError(f"Missing {data / marker}")
    conf = json.loads((data / "models/config.json").read_text(encoding="utf-8"))
    models = ["svr.joblib", "references.npz", "config.json"] + [
        f"tcn_{s}.pt" for s in conf["tcn_seeds"]
    ]
    examples = [f"c{i}_final.csv" for i in range(1, 7)] + [
        "wear_loto_components.csv", "wear_loto_hybrid.csv", "rul_loto.csv",
        "wear_loto_components.json", "wear_loto_hybrid.json", "rul_loto.json",
    ]
    for name in ("app.py", "engine.py", "test_release.py"):
        shutil.copy2(HERE / name, dst / name)
    for folder, names, source in (
        ("models", models, "models"), ("data", examples, "examples")
    ):
        (dst / folder).mkdir()
        for name in names:
            shutil.copy2(data / source / name, dst / folder / name)
    for source in (project / "src").rglob("*.py"):
        target = dst / source.relative_to(project)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    theme = HERE / ".streamlit/config.toml"
    if theme.is_file():
        (dst / ".streamlit").mkdir(exist_ok=True)
        shutil.copy2(theme, dst / ".streamlit/config.toml")
    write(dst / "README.md", README)
    write(dst / "launch.py", LAUNCH)
    write(dst / "check_portable.py", CHECK)
    write(dst / "start.bat", START_BAT, bat=True)
    write(dst / "check.bat", CHECK_BAT, bat=True)
    write(dst / "setup_env.py", SETUP_ENV)
    maj, minor = sys.version_info[:2]
    write(dst / "setup.bat", SETUP_BAT.format(version=f"{maj}.{minor}",major=maj,minor=minor), bat=True)

def make_requirements(dst: Path):
    dependencies = dependency_closure()
    torch = dependencies["torch"].version.split("+")[0]
    # CUDA-specific packages are not needed by the CPU version.
    excluded = ("nvidia-", "cuda-", "triton", "pytorch-triton")
    req = [f"{d.metadata['Name']}=={d.version}"
           for key,d in sorted(dependencies.items())
           if key != "torch" and not key.startswith(excluded)]
    lock = [f"{d.metadata['Name']}=={d.version}" for _,d in sorted(dependencies.items())]
    write(dst / "requirements.txt", "\n".join(req)+"\n")
    write(dst / "requirements-lock.txt", "\n".join(lock)+"\n")
    spec = {"python":list(sys.version_info[:2]),"bits":struct.calcsize("P")*8,
            "machine":platform.machine().lower(),"torch_cpu_version":torch}
    write(dst / "environment.json",json.dumps(spec,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parent)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if os.name!="nt":
        raise SystemExit("Build on the Windows computer where NIR was trained.")
    project=args.project.resolve()
    out=(args.output or project/"ToolWearMonitor_portable").resolve()
    if out.exists():
        raise SystemExit(f"Output already exists: {out}. Rename it or select --output.")
    dependency_closure()
    out.mkdir(parents=True)
    pending=out/"BUILD_INCOMPLETE"
    pending.touch()
    copy_app(project,out)
    make_requirements(out)
    # Check the data and exported calculations using the research environment.
    # A full checkpoint check runs during setup on the recipient's machine.
    subprocess.run([sys.executable,str(out/"test_release.py")],cwd=out,check=True)
    make_exe(out)
    (out/"BUILD_OK").write_text("Application files and stored forecasts checked. Run setup.bat.",encoding="utf-8")
    pending.unlink()
    assert not (out/"runtime").exists() and not (out/".venv").exists()
    size=sum(p.stat().st_size for p in out.rglob("*") if p.is_file())/1024**2
    print(f"READY: {out} ({size:.1f} MB)")
    print("Run setup.bat once, then ToolWearMonitor.exe or start.bat.")
    print("Distribute the folder before setup; exclude .venv and ENVIRONMENT_OK from any release.")

if __name__=="__main__":
    main()
