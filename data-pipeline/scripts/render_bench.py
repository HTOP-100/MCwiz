"""Time the labeling mod's proposal overlay in a real client, with nobody at the keyboard.

Starts the review server, starts a development client of the mod (`gradlew runClient`) that joins it
as a player of its own, puts that player at a spot, and waits. The client does the rest: with the
environment variable MCWIZ_BENCH set, the mod turns the overlay on, waits for the masks, stands,
flies, and turns, and writes `bench.json` and screenshots into the output directory
(`com.mcwiz.labeler.dev.RenderBench`). Afterwards the server is stopped and the files of the bench
player are removed from the review world.

Usage:
    python render_bench.py <out_dir> [--at "x y z yaw pitch"] [--player MaskBench]

A game window opens for about a minute and a half; keys pressed in it spoil the run. The review
server must not be running, and its `logs/latest.log` is rotated by the start. The development
client needs the game's assets in Gradle's Loom cache (`~/.gradle/caches/fabric-loom/assets`).
Its game directory is `labeling-mod/run`; the options written there when it has none switch off
everything that would cap or pause the frames.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
REPO = Path(__file__).resolve().parents[2]
# Without these a fresh client stops at the first-run screens, pauses when its window loses focus,
# and caps its frames (vsync, the frame limit, and 30 a second after a minute without input).
CLIENT_OPTIONS = """onboardAccessibility:false
pauseOnLostFocus:false
enableVsync:false
maxFps:260
inactivityFpsLimit:"minimized"
renderDistance:12
skipMultiplayerWarning:true
joinedFirstServer:true
tutorialStep:none
narrator:0
soundCategory_master:0.0
fullscreen:false
overrideWidth:1600
overrideHeight:900
"""


def offline_uuid(name: str) -> str:
    """The id an offline-mode server gives a player name (Java's UUID.nameUUIDFromBytes)."""
    digest = bytearray(hashlib.md5(("OfflinePlayer:" + name).encode("utf-8")).digest())
    digest[6] = (digest[6] & 0x0F) | 0x30
    digest[8] = (digest[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(digest)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--server-dir", type=Path, default=Path(r"D:\Projects\MCwiz-data\review_server"))
    parser.add_argument("--mod-dir", type=Path, default=REPO / "labeling-mod")
    parser.add_argument("--java-home", default=r"C:\Program Files\Zulu\zulu-21")
    parser.add_argument("--at", default="120 150 120 -45 30", help="Where the player stands: x y z yaw pitch")
    parser.add_argument("--player", default="MaskBench")
    parser.add_argument("--port", type=int, default=25565)
    parser.add_argument("--client-timeout", type=float, default=900.0)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    java = str(Path(args.java_home) / "bin" / "java.exe")
    options = args.mod_dir / "run" / "options.txt"
    if not options.exists():
        options.parent.mkdir(parents=True, exist_ok=True)
        options.write_text(CLIENT_OPTIONS, encoding="utf-8")

    server = subprocess.Popen(
        [java, "-Xms1G", "-Xmx3G", "-jar", "server.jar", "nogui"],
        cwd=args.server_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    state = {"ready": False, "joined": False}

    def read_server() -> None:
        assert server.stdout is not None
        with (out_dir / "server.log").open("w", encoding="utf-8") as log:
            for line in server.stdout:
                log.write(line)
                log.flush()
                text = ANSI.sub("", line.rstrip())
                if "Done (" in text:
                    state["ready"] = True
                if f"{args.player} joined the game" in text:
                    state["joined"] = True

    threading.Thread(target=read_server, daemon=True).start()

    def say(command: str) -> None:
        assert server.stdin is not None
        server.stdin.write(command + "\n")
        server.stdin.flush()

    code = 1
    try:
        started = time.time()
        while not state["ready"]:
            if server.poll() is not None:
                print("the server exited before it was ready", flush=True)
                return 1
            if time.time() - started > 600:
                print("the server did not start in time", flush=True)
                return 1
            time.sleep(0.5)
        print(f"server ready after {time.time() - started:.0f}s", flush=True)

        env = dict(os.environ)
        env["JAVA_HOME"] = args.java_home
        env["PATH"] = str(Path(args.java_home) / "bin") + os.pathsep + env["PATH"]
        env["MCWIZ_BENCH"] = str(out_dir)
        # On a laptop with two graphics cards Java would get the weak one. This puts it on the NVIDIA card.
        env["SHIM_MCCOMPAT"] = "0x800000001"
        with (out_dir / "client.log").open("w", encoding="utf-8") as client_log:
            client = subprocess.Popen(
                [str(args.mod_dir / "gradlew.bat"), "runClient", "--console=plain",
                 f"--args=--username {args.player} --quickPlayMultiplayer localhost:{args.port}"],
                cwd=args.mod_dir, env=env, stdout=client_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
            started = time.time()
            teleported = False
            while client.poll() is None:
                if state["joined"] and not teleported:
                    say(f"tp {args.player} {args.at}")
                    teleported = True
                    print(f"player joined after {time.time() - started:.0f}s, teleported", flush=True)
                if time.time() - started > args.client_timeout:
                    print("the client did not finish in time, killing it", flush=True)
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(client.pid)], capture_output=True)
                    break
                time.sleep(0.5)
            code = client.wait()
            print(f"client exited with code {code} after {time.time() - started:.0f}s", flush=True)
    finally:
        try:
            say("stop")
            server.wait(timeout=180)
        except Exception:
            server.kill()
        print(f"server stopped with code {server.wait()}", flush=True)
        player_id = offline_uuid(args.player)
        for rel in (f"world/playerdata/{player_id}.dat", f"world/playerdata/{player_id}.dat_old",
                    f"world/stats/{player_id}.json", f"world/advancements/{player_id}.json"):
            path = args.server_dir / rel
            if path.exists():
                path.unlink()
                print(f"removed {rel}", flush=True)
    result = out_dir / "bench.json"
    if result.exists():
        print(result.read_text(encoding="utf-8"), flush=True)
        return 0
    print("no bench.json was written; see client.log in the output directory", flush=True)
    return code or 1


if __name__ == "__main__":
    sys.exit(main())
