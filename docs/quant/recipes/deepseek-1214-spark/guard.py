"""Container supervisor: preserve enough GB10 unified memory to keep the host responsive."""

import os
import signal
import socket
import subprocess
import sys
import time


def available():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))


class Peer:
    """If the other container dies, NCCL can keep this rank alive indefinitely."""

    def __init__(self, local, remote, tag, port=25001):
        self.addr = (remote, port)
        self.tag = tag.encode("ascii")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((local, port))
        self.sock.setblocking(False)
        self.send_at = 0
        self.expires = time.monotonic() + 120
        self.connected = False

    def alive(self):
        now = time.monotonic()
        if now >= self.send_at:
            self.send_at = now + 2
            try:
                self.sock.sendto(self.tag, self.addr)
            except OSError:
                pass  # Let the deadline handle transient link failures.
        for _ in range(32):
            try:
                data, source = self.sock.recvfrom(128)
            except BlockingIOError:
                break
            if source == self.addr and data == self.tag:
                self.expires = now + 90
                if not self.connected:
                    print("TP2 peer heartbeat established", flush=True)
                    self.connected = True
        return now < self.expires


def main():
    floor = 1536 * 1024
    deadline = int(os.environ.get("SERVE_UNTIL", "0"))
    peer = Peer(os.environ["VLLM_HOST_IP"], os.environ["TP_PEER_IP"], os.environ["TP_START_ID"])
    child = subprocess.Popen(sys.argv[1:], start_new_session=True)

    def stop(sig, frame):
        child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open("/root/.cache/memory.csv", "a", buffering=1) as log:
        while child.poll() is None:
            free = available()
            log.write(f"{time.time():.3f},{free}\n")
            reason = None
            if free < floor:
                reason = f"Memory guard: {free} KiB available, below {floor}"
            elif deadline and time.time() >= deadline:
                reason = "Serving deadline reached"
            elif not peer.alive():
                reason = "TP2 peer heartbeat timed out (check UDP 25001 on the fabric)"
            if reason:
                print(f"{reason}; stopping this rank", file=sys.stderr, flush=True)
                os.killpg(child.pid, signal.SIGKILL)
                return 70
            time.sleep(0.5)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
