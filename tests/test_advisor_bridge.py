"""A missing Windows endpoint must close the bridge connection without recursion."""

import asyncio
import contextlib
import importlib.util
import socket
import sys
from pathlib import Path


def test_bridge_uses_separate_upstream_port_and_reaps_helper(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/local_advisor/loopback_bridge.py"
    spec = importlib.util.spec_from_file_location("advisor_bridge_test", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        listener_port = unused.getsockname()[1]
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        missing_upstream = reserved.getsockname()[1]
        calls = tmp_path / "calls.txt"
        helper = tmp_path / "helper.py"
        helper.write_text(
            "import pathlib,socket,sys\n"
            f"pathlib.Path({str(calls)!r}).open('a').write(sys.argv[-1]+'\\n')\n"
            "try: socket.create_connection(('127.0.0.1',int(sys.argv[-1])),timeout=1)\n"
            "except OSError: pass\n"
        )

        async def check():
            serving = asyncio.create_task(
                bridge.serve(
                    listener_port, sys.executable, str(helper), upstream_port=missing_upstream
                )
            )
            try:
                for _ in range(50):
                    try:
                        reader, writer = await asyncio.open_connection("127.0.0.1", listener_port)
                        break
                    except ConnectionRefusedError:
                        await asyncio.sleep(0.01)
                else:
                    raise AssertionError("Bridge did not start")
                writer.write(b"GET /props HTTP/1.0\r\n\r\n")
                await writer.drain()
                assert await asyncio.wait_for(reader.read(), timeout=3) == b""
                writer.close()
                await writer.wait_closed()
                assert calls.read_text().splitlines() == [str(missing_upstream)]
            finally:
                serving.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await serving

        asyncio.run(check())
