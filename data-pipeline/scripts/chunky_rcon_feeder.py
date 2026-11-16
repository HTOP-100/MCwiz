"""Feed Chunky commands via RCON, waiting for each task to finish."""
from __future__ import annotations

import argparse
import socket
import struct
import time
from pathlib import Path


class RconClient:
    def __init__(self, host, port, password):
        self.host = host
        self.port = port
        self.password = password
        self.sock = None
        self.request_id = 0

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(300)
        self.sock.connect((self.host, self.port))
        self._send(3, self.password)
        resp_id, _ = self._recv()
        if resp_id == -1:
            raise ConnectionRefusedError("RCON auth failed")

    def command(self, cmd):
        self._send(2, cmd)
        _, payload = self._recv()
        return payload

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def reconnect(self):
        self.close()
        time.sleep(2)
        self.connect()

    def safe_command(self, cmd):
        for attempt in range(3):
            try:
                return self.command(cmd)
            except (ConnectionError, socket.timeout, OSError):
                print("    Connection lost, reconnecting...")
                self.reconnect()
        raise ConnectionError("Failed after 3 reconnect attempts")

    def _send(self, ptype, payload):
        self.request_id += 1
        data = struct.pack("<ii", self.request_id, ptype) + payload.encode("utf-8") + b"\x00\x00"
        self.sock.sendall(struct.pack("<i", len(data)) + data)

    def _recv(self):
        raw_len = self._recvall(4)
        length = struct.unpack("<i", raw_len)[0]
        data = self._recvall(length)
        resp_id = struct.unpack("<i", data[0:4])[0]
        payload = data[8:-2].decode("utf-8", errors="replace")
        return resp_id, payload

    def _recvall(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Connection closed")
            buf += chunk
        return buf


def wait_for_idle(rcon, poll_interval=5.0):
    time.sleep(2)
    while True:
        resp = rcon.safe_command("chunky progress")
        resp_clean = resp.strip()
        if "Task finished" in resp or "not started" in resp.lower():
            if resp_clean:
                print("    " + resp_clean)
            return
        if "%" not in resp:
            return
        if resp_clean:
            print("    " + resp_clean, end="\r")
        time.sleep(poll_interval)


def feed_commands(rcon, commands_file, poll_interval, skip_tasks=0):
    lines = commands_file.read_text().splitlines()
    total_tasks = sum(1 for l in lines if l.strip() == "chunky start")
    task_num = 0
    pending_task = False

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line == "chunky start":
            task_num += 1
            if task_num <= skip_tasks:
                pending_task = False
                continue
            resp = rcon.safe_command(line)
            print("  > " + line)
            if resp.strip():
                print("    " + resp.strip())
            print("[%d/%d] Waiting for task..." % (task_num, total_tasks))
            wait_for_idle(rcon, poll_interval)
            print("[%d/%d] Done." % (task_num, total_tasks))
            pending_task = False
        else:
            if line.startswith("chunky world") or line.startswith("chunky shape") or line.startswith("chunky corners"):
                pending_task = True
                if task_num + 1 <= skip_tasks:
                    continue
            resp = rcon.safe_command(line)
            print("  > " + line)
            if resp.strip():
                print("    " + resp.strip())


def main():
    parser = argparse.ArgumentParser(description="Feed Chunky commands via RCON")
    parser.add_argument("commands_file", type=Path)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=25575)
    parser.add_argument("--password", required=True)
    parser.add_argument("--poll-interval", type=float, default=5.0,
                        help="Seconds between progress polls (default: 5)")
    parser.add_argument("--skip", type=int, default=0,
                        help="Skip first N tasks (resume from task N+1)")
    args = parser.parse_args()

    rcon = RconClient(args.host, args.port, args.password)
    print("Connecting to %s:%d..." % (args.host, args.port))
    rcon.connect()
    print("Connected. Feeding commands...")
    if args.skip:
        print("Skipping first %d tasks." % args.skip)

    try:
        feed_commands(rcon, args.commands_file, args.poll_interval, skip_tasks=args.skip)
        print("\nAll tasks complete.")
    finally:
        rcon.close()


if __name__ == "__main__":
    main()
