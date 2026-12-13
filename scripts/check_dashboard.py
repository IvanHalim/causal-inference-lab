"""Smoke-test the documented Streamlit server on loopback and stop it after the check."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def check(port):
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT/"app.py"), "--server.headless", "true",
               "--server.address", "127.0.0.1", "--server.port", str(port), "--browser.gatherUsageStats", "false"]
    # A pre-existing server must never be mistaken for this process.
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    with tempfile.TemporaryFile(mode="w+") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                if server.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read())
                try:
                    with urlopen(url+"/_stcore/health", timeout=2) as response:
                        if response.status == 200 and response.read() == b"ok":
                            break
                except URLError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("Streamlit health check timed out.")
            with urlopen(url, timeout=3) as response:
                if response.status != 200 or b"<html" not in response.read():
                    raise RuntimeError("Streamlit did not return its HTML entry page.")
            print(f"HTTP 200 for / and /_stcore/health on {url}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18547)
    check(parser.parse_args().port)
