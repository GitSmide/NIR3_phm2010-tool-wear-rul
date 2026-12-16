"""Start the local Streamlit app using the bundled interpreter."""
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

def main():
    from streamlit.web import cli
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    sys.argv = [
        "streamlit", "run", str(ROOT / "app.py"),
        "--server.address", "127.0.0.1",
        "--server.port", str(port),
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
        "--server.fileWatcherType", "none",
    ]
    print(f"ToolWear Monitor: http://127.0.0.1:{port}", flush=True)
    cli.main()

if __name__ == "__main__":
    main()
