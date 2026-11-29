"""Start a detached Windows-loopback bridge if WSL cannot reach the model directly."""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def models(client, port):
    try:
        with client.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
            return [row["id"] for row in json.load(response)["data"]]
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--upstream-port", type=int)
    parser.add_argument("--windows-python", required=True)
    parser.add_argument("--windows-script", required=True)
    parser.add_argument("--bridge", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    existing = models(client, args.port)
    if args.model in existing:
        return
    if existing:
        raise SystemExit("Another model endpoint already uses this WSL loopback port")
    folder = Path.home() / ".local/state/simjecture-advisor" / str(args.port)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (folder / "bridge.log").open("ab") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                args.bridge,
                "serve",
                "--port",
                str(args.port),
                "--windows-python",
                args.windows_python,
                "--windows-script",
                args.windows_script,
                *(["--upstream-port", str(args.upstream_port)] if args.upstream_port else []),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    for _ in range(20):
        if child.poll() is not None:
            raise SystemExit(f"Bridge exited with {child.returncode}. See {folder}/bridge.log")
        if args.model in models(client, args.port):
            (folder / "bridge.pid").write_text(str(child.pid) + "\n")
            return
        time.sleep(0.25)
    child.terminate()
    raise SystemExit(f"Could not reach model on WSL loopback. See {folder}/bridge.log")


if __name__ == "__main__":
    main()
