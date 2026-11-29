"""Forward WSL loopback connections through Windows interop to Windows loopback."""

import argparse
import asyncio
import contextlib
import os
import socket
import sys
import threading
from pathlib import Path


def windows_stream(port):
    """One binary stdio channel represents one TCP connection, including streaming HTTP."""
    import msvcrt

    msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as upstream:
        upstream.settimeout(None)

        def upload():
            try:
                while chunk := os.read(sys.stdin.fileno(), 65536):
                    upstream.sendall(chunk)
            except OSError:
                pass
            finally:
                with contextlib.suppress(OSError):
                    upstream.shutdown(socket.SHUT_WR)

        threading.Thread(target=upload, daemon=True).start()
        while chunk := upstream.recv(65536):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()


def interop_env():
    # WSL can retire the launching shell's socket while the service remains alive.
    env = os.environ.copy()
    if not Path(env.get("WSL_INTEROP") or "/nonexistent").is_socket():
        sockets = sorted(
            Path("/run/WSL").glob("*_interop"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        for path in sockets:
            if path.is_socket():
                env["WSL_INTEROP"] = str(path)
                break
    return env


async def serve(port, windows_python, windows_script, upstream_port=None):
    async def forward(reader, writer):
        process = None
        tasks = set()
        try:
            process = await asyncio.create_subprocess_exec(
                windows_python,
                "-u",
                windows_script,
                "stream",
                "--port",
                str(upstream_port or port),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                env=interop_env(),
            )

            async def upload():
                try:
                    while chunk := await reader.read(65536):
                        process.stdin.write(chunk)
                        await process.stdin.drain()
                finally:
                    process.stdin.close()

            async def download():
                while chunk := await process.stdout.read(65536):
                    writer.write(chunk)
                    await writer.drain()

            up = asyncio.create_task(upload())
            down = asyncio.create_task(download())
            tasks = {up, down}
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if up in done and not down.done():
                await down
        except (ConnectionError, OSError) as error:
            print(f"Connection ended: {error}", file=sys.stderr, flush=True)
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if process:
                process.stdin.close()
                with contextlib.suppress(ProcessLookupError):
                    if process.returncode is None:
                        process.terminate()
                await process.wait()
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    server = await asyncio.start_server(forward, "127.0.0.1", port)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serve", "stream"])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--windows-python")
    parser.add_argument("--windows-script")
    parser.add_argument("--upstream-port", type=int)
    args = parser.parse_args()
    if args.mode == "stream":
        windows_stream(args.port)
    else:
        asyncio.run(serve(args.port, args.windows_python, args.windows_script, args.upstream_port))
