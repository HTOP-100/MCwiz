"""Generate a world nobody played in: start a Paper server, let Chunky fill a square, stop it.

Such a world holds natural terrain and generated structures only, so every object the detector
finds in it is false and every block is a free negative label. One is needed for every game
version whose world generator the detector should know.

Usage:
    python pregen_world.py <server_dir> --java <java.exe> --radius 3072

`server_dir` must hold the Paper jar as `server.jar`, `eula.txt`, `server.properties`, and Chunky
in `plugins`. Commands go to the server console over stdin; everything the server prints goes to
`<server_dir>/pregen.log`, and a progress line is repeated on stdout.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("server_dir", type=Path)
    parser.add_argument("--java", default="java")
    parser.add_argument("--jar", default="server.jar")
    parser.add_argument("--world", default="world", help="Bukkit name of the world to fill")
    parser.add_argument("--radius", type=int, default=3072, help="Half the side of the square, in blocks")
    parser.add_argument("--center", type=int, nargs=2, default=(0, 0), metavar=("X", "Z"))
    parser.add_argument("--corners", type=int, nargs=4, action="append", metavar=("X1", "Z1", "X2", "Z2"),
                        help="A rectangle to fill instead of the square, by two corners in blocks, both inclusive; "
                             "repeat it to fill several, one after another (a region is 512 blocks: 0 0 511 511)")
    parser.add_argument("--pattern", default=None,
                        help="Chunky's order of generation (region, concentric, loop, spiral); its default if left out")
    parser.add_argument("--xmx", default="4G")
    parser.add_argument("--timeout", type=float, default=4 * 3600, help="Seconds before the run is given up")
    args = parser.parse_args()

    server_dir = args.server_dir.resolve()
    log_path = server_dir / "pregen.log"
    process = subprocess.Popen(
        [args.java, "-Xms1G", f"-Xmx{args.xmx}", "-jar", args.jar, "nogui"],
        cwd=server_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    # Every area is one Chunky task; `finished` counts the tasks that are done.
    if args.corners:
        areas = [["chunky shape rectangle", f"chunky corners {x1} {z1} {x2} {z2}"] for x1, z1, x2, z2 in args.corners]
    else:
        areas = [["chunky shape square", f"chunky center {args.center[0]} {args.center[1]}",
                  f"chunky radius {args.radius}"]]
    state = {"ready": False, "finished": 0}

    def send(command: str) -> None:
        assert process.stdin is not None
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_output() -> None:
        assert process.stdout is not None
        with log_path.open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                text = line.strip()
                if "Done (" in text and not state["ready"]:
                    state["ready"] = True
                    print(text, flush=True)
                elif "[Chunky]" in text:
                    print(text, flush=True)
                    if "Task finished" in text:
                        state["finished"] += 1
                elif "ERROR" in text or "Exception" in text:
                    print(text, flush=True)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = time.time()
    started_areas = 0
    stopping = False
    while process.poll() is None:
        time.sleep(1.0)
        if state["ready"] and started_areas < len(areas) and state["finished"] == started_areas:
            commands = ["chunky quiet 60"]
            if args.pattern:
                commands.append(f"chunky pattern {args.pattern}")
            commands += [f"chunky world {args.world}", *areas[started_areas], "chunky start"]
            started_areas += 1
            for command in commands:
                send(command)
                time.sleep(0.5)
        if state["finished"] == len(areas) and not stopping:
            stopping = True
            send("save-all flush")
            time.sleep(5.0)
            send("stop")
        if time.time() - started > args.timeout and not stopping:
            stopping = True
            print("Timed out; stopping the server", flush=True)
            send("chunky cancel")
            send("chunky confirm")
            send("stop")
    reader.join(timeout=10)
    print(f"Server exited with code {process.returncode} after {time.time() - started:.0f}s; "
          f"finished {state['finished']} of {len(areas)} areas", flush=True)
    return 0 if state["finished"] == len(areas) and process.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
