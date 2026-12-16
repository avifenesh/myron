"""Run both ranks from a controller with SSH access. No controller GPU required."""

import argparse
import hashlib
import re
import shlex
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def remote(host, command, timeout=60):
    return subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
        timeout=timeout,
        capture_output=True,
        text=True,
        check=False,
    )


def checked(host, command, timeout=60):
    out = remote(host, command, timeout)
    if out.returncode:
        raise RuntimeError(f"{host}: {out.stdout[-1800:]} {out.stderr[-1800:]}")
    return out.stdout.strip()


def both(hosts, task):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(task, hosts))


def fingerprint(root):
    """Bind both launches to the same runtime files, including the complete patch set."""
    files = [p for p in root.iterdir() if p.suffix in {".py", ".sh", ".env", ".sha256", ".json"}]
    for folder in ("kernels", "patches"):
        files.extend(
            p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts
        )
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "up", "status", "logs", "down"))
    ap.add_argument("--head", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--profile", choices=("text", "vision"), default="text")
    ap.add_argument("--dir", default=".cache/drinkme-1214/recipe", help="relative to each remote home")
    ap.add_argument("--model", help="absolute path on both Sparks; default ~/models/<checkpoint>")
    ap.add_argument("--cache", help="absolute path on both Sparks; default ~/.cache/drinkme-1214")
    ap.add_argument("--nic", default="enp1s0f0np0")
    ap.add_argument("--hca", default="rocep1s0f0")
    ap.add_argument("--nccl-hcas", help="optional comma-separated list of connected HCAs")
    ap.add_argument("--tune", action="store_true", help="enable DSpark policy reload and counters")
    ap.add_argument("--until", type=int, default=0, help="stop both ranks at this Unix time")
    args = ap.parse_args()
    hosts = (args.head, args.worker)
    if args.head == args.worker or any(not re.fullmatch(r"[\w.][\w.@-]*", h) for h in hosts):
        ap.error("supply two different SSH hosts")
    if (
        not re.fullmatch(r"[\w.][\w./-]*", args.dir)
        or ".." in Path(args.dir).parts
        or not Path(args.dir).parts
    ):
        ap.error("--dir must name a dedicated directory under each remote home")
    if args.action == "up" and args.until and args.until < time.time() + 300:
        ap.error("allow at least five minutes before --until")
    if any(p and not Path(p).is_absolute() for p in (args.model, args.cache)):
        ap.error("--model and --cache must be absolute")
    env = {
        "FAB_IF": args.nic,
        "FAB_HCA": args.hca,
        "NCCL_HCAS": args.nccl_hcas,
        "MODEL_DIR": args.model,
        "CACHE_DIR": args.cache,
        "TUNE": str(int(args.tune)),
        "SERVE_UNTIL": str(args.until),
    }
    node = shlex.join(["env", *(f"{k}={v}" for k, v in env.items() if v), "bash", args.dir + "/node.sh"])

    def run(host, task, timeout=60):
        text = checked(host, f"{node} {task}", timeout)
        print(f"[{host}] {text}", flush=True)
        return text

    here = Path(__file__).resolve().parent

    def check_files(host):
        script = "from pathlib import Path; from pair import fingerprint; print(fingerprint(Path('.')))"
        command = f"cd {shlex.quote(args.dir)} && python3 -B -c {shlex.quote(script)}"
        if checked(host, command) != fingerprint(here):
            raise RuntimeError(f"{host}: recipe differs; run prepare with a clean --dir")

    def prepare(host):
        if remote(host, "docker inspect drinkme-1214 >/dev/null 2>&1").returncode == 0:
            raise RuntimeError(f"{host}: stop the existing recipe before preparing a new one")
        checked(host, shlex.join(["mkdir", "-p", args.dir]))
        subprocess.run(
            [
                "rsync",
                "-ac",
                "--exclude=__pycache__",
                "--exclude=.git",
                f"{here}/",
                f"{host}:{args.dir}/",
            ],
            timeout=120,
            check=True,
        )
        check_files(host)
        run(host, "pull", 3600)
        run(host, "preflight")
        run(host, "verify", 3600)
        run(host, "check", 180)
        run(host, "build", 1300)

    if args.action == "prepare":
        both(hosts, prepare)
        return
    if args.action != "up":
        task = "stop" if args.action == "down" else args.action
        both(hosts, lambda h: run(h, task))
        return

    both(hosts, check_files)
    both(hosts, lambda h: run(h, "preflight"))
    # Verify before either rank starts waiting for the other.
    both(hosts, lambda h: run(h, "verify", 3600))
    addresses = both(hosts, lambda h: run(h, "fabric").split()[0])
    if len(set(addresses)) < 2:
        raise RuntimeError("both ranks reported the same fabric IP")
    for i, host in enumerate(hosts):
        route = checked(host, f"ip -4 route get {addresses[1 - i]}")
        if f"dev {args.nic} " not in route or f"src {addresses[i]} " not in route:
            raise RuntimeError(f"{host}: route does not use the selected RoCE port: {route}")
    if remote(args.head, "curl -s --max-time 2 http://127.0.0.1:8000/health").returncode == 0:
        raise RuntimeError("head API port already in use")
    tag = uuid.uuid4().hex
    started = time.monotonic()

    def start(host):
        rank = hosts.index(host)
        run(host, f"start {rank} {addresses[0]} {args.profile} {tag} {addresses[1 - rank]}", 120)

    def status(host):
        reply = remote(host, f"{node} status {tag}", 20)
        if reply.returncode == 255:
            return False
        if reply.returncode or not reply.stdout.startswith("running "):
            if reply.stdout.startswith("exited "):
                run(host, "logs 50")
            raise RuntimeError(f"{host}: rank stopped: {reply.stdout}")
        return True

    try:
        both(hosts, start)
        while time.monotonic() - started < 1200:
            if all(both(hosts, status)):
                ready = remote(args.head, "curl -fsS --max-time 4 http://127.0.0.1:8000/v1/models")
                if ready.returncode == 0 and '"dsv41"' in ready.stdout:
                    print(
                        f"Ready after {time.monotonic() - started:.1f}s on {args.head} (127.0.0.1:8000)"
                    )
                    return
            time.sleep(5)
        raise TimeoutError("TP2 did not become ready within 20 minutes")
    except BaseException:
        both(hosts, lambda h: remote(h, f"{node} stop {tag}"))
        raise


if __name__ == "__main__":
    main()
