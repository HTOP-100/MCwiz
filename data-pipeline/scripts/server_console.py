"""Start a Minecraft server, type commands into its console, and stop it.

For trying a plugin on a server version without a player: the commands' answers come back on
stdout, everything the server printed goes to `<server_dir>/console.log`.

Usage:
    python server_console.py <server_dir> --java <java.exe> "mcwiz status" "mcwiz lookup w:world"

A command of the form `sleep:<seconds>` waits instead. The server is given `--wait` seconds after
each command to answer, and is stopped at the end whatever happened.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("server_dir", type=Path)
    parser.add_argument("commands", nargs="*")
    parser.add_argument("--java", default="java")
    parser.add_argument("--jar", default="server.jar")
    parser.add_argument("--xmx", default="2G")
    parser.add_argument("--wait", type=float, default=2.0, help="Seconds to let each command answer")
    parser.add_argument("--start-timeout", type=float, default=600.0)
    parser.add_argument("--show", default="", help="Regex of startup lines to print too (e.g. MCwiz|ERROR)")
    args = parser.parse_args()

    server_dir = args.server_dir.resolve()
    process = subprocess.Popen(
        [args.java, f"-Xmx{args.xmx}", "-jar", args.jar, "nogui"],
        cwd=server_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    state = {"ready": False, "echo": False}
    show = re.compile(args.show) if args.show else None

    def read_output() -> None:
        assert process.stdout is not None
        with (server_dir / "console.log").open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                text = ANSI.sub("", line.rstrip())
                if "Done (" in text:
                    state["ready"] = True
                if state["echo"] or (show is not None and show.search(text)):
                    print(text, flush=True)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = time.time()
    while not state["ready"]:
        if process.poll() is not None:
            print(f"The server exited with code {process.returncode} before it was ready", flush=True)
            return 1
        if time.time() - started > args.start_timeout:
            print("The server did not start in time", flush=True)
            process.kill()
            return 1
        time.sleep(0.5)
    print(f"--- server ready after {time.time() - started:.0f}s", flush=True)
    time.sleep(1.0)
    state["echo"] = True
    assert process.stdin is not None
    for command in args.commands:
        if command.startswith("sleep:"):
            time.sleep(float(command.split(":", 1)[1]))
            continue
        print(f"> {command}", flush=True)
        process.stdin.write(command + "\n")
        process.stdin.flush()
        time.sleep(args.wait)
    state["echo"] = False
    process.stdin.write("stop\n")
    process.stdin.flush()
    try:
        process.wait(timeout=120)
    except subprocess.TimeoutExpired:
        process.kill()
    reader.join(timeout=10)
    print(f"--- server stopped with code {process.wait()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
