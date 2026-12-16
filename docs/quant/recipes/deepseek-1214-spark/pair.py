"""Launch patched vLLM on two Sparks from one machine with SSH access."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


def remote(host, command, timeout=60):
    return subprocess.run(
        [*SSH, "-n", host, command],
        timeout=timeout,
        capture_output=True,
        text=True,
        check=False,
    )


def checked(host, command, timeout=60):
    out = remote(host, command, timeout)
    if out.returncode:
        raise RuntimeError(f"{host}: {out.stdout[-1800:]} {out.stderr[-1800:]}".rstrip())
    return out.stdout.strip()


def both(hosts, task):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(task, hosts))


def ask(head, prompt):
    """Feed the request over SSH stdin so user text never enters a remote shell command."""
    body = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    command = (
        "curl -fsS --max-time 1800 http://127.0.0.1:8000/v1/chat/completions "
        "-H 'Content-Type: application/json' -d @-"
    )
    reply = subprocess.run(
        [*SSH, head, command],
        input=json.dumps(body).encode(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=1820,
    )
    return json.loads(reply.stdout)["choices"][0]["message"]["content"].strip()


def discover(hosts, folder):
    """Select matching IPv4 RoCE links that route directly in both directions."""
    a, b = both(hosts, lambda h: json.loads(checked(h, f"python3 {folder}/fabric.py --list")))
    links = []
    for hca in sorted(a.keys() & b.keys(), key=lambda name: (name != "rocep1s0f0", name)):
        left, right = a[hca], b[hca]
        if left["nic"] != right["nic"] or left["ip"] == right["ip"]:
            continue
        valid = True
        for host, src, dst in zip(hosts, (left, right), (right, left)):
            reply = remote(host, shlex.join(["ip", "-j", "-4", "route", "get", dst["ip"]]))
            if reply.returncode:
                valid = False
                break
            route = json.loads(reply.stdout)[0]
            if route.get("dev") != src["nic"] or route.get("prefsrc") != src["ip"] or "gateway" in route:
                valid = False
                break
        if valid:
            links.append(hca)
    if not links:
        raise RuntimeError(
            f"No matching directly routed RoCE v2 ports. {hosts[0]}: {a}; {hosts[1]}: {b}. "
            "Check rdma link show and ip -br -4 addr on both Sparks, or set --nic and --hca."
        )
    return a[links[0]]["nic"], links[0], ",".join(links)


def fingerprint(root):
    """Bind both launches to the same runtime files, including the complete patch set."""
    files = [p for p in root.iterdir() if p.suffix in {".py", ".sh", ".env", ".sha256", ".json"}]
    for folder in ("kernels", "patches"):
        files.extend(p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog="First run: python3 pair.py launch --head spark-a --worker spark-b --download",
    )
    ap.add_argument(
        "action",
        choices=("launch", "ask", "prepare", "up", "status", "logs", "down"),
        help="launch prepares both nodes, starts them and checks the first answer",
    )
    ap.add_argument("--head", required=True, help="SSH name of the Spark serving the API")
    ap.add_argument("--worker", help="SSH name of the second Spark (required except for ask)")
    ap.add_argument("--prompt", help="question for ask")
    ap.add_argument(
        "--download",
        action="store_true",
        help="fetch missing 1214 files with hf on both nodes (407 GB each from scratch)",
    )
    ap.add_argument("--profile", choices=("text", "vision"), default="text")
    ap.add_argument("--dir", default=".cache/drinkme-1214/recipe", help="relative to each remote home")
    ap.add_argument("--model", help="absolute path on both Sparks; default ~/models/<checkpoint>")
    ap.add_argument("--cache", help="absolute path on both Sparks; default ~/.cache/drinkme-1214")
    ap.add_argument("--nic", help="RoCE network interface (default: detect)")
    ap.add_argument("--hca", help="matching RDMA device (default: detect)")
    ap.add_argument("--nccl-hcas", help="optional comma-separated list of connected HCAs")
    ap.add_argument("--tune", action="store_true", help="enable DSpark policy reload and counters")
    ap.add_argument("--until", type=int, default=0, help="stop both ranks at this Unix time")
    args = ap.parse_args()
    hosts = (args.head, args.worker)
    if any(h is not None and not re.fullmatch(r"[\w.][\w.@-]*", h) for h in hosts):
        ap.error("use SSH names, for example user@spark-a")
    if args.download and args.action not in ("launch", "prepare"):
        ap.error("--download is only for launch or prepare")
    if args.action == "ask":
        if not args.prompt:
            ap.error('ask requires --prompt "your question"')
        print(ask(args.head, args.prompt))
        return
    if args.prompt is not None:
        ap.error("--prompt is only for ask")
    if not args.worker or args.head == args.worker:
        ap.error("supply two different SSH hosts")
    if (
        not re.fullmatch(r"[\w.][\w./-]*", args.dir)
        or ".." in Path(args.dir).parts
        or not Path(args.dir).parts
    ):
        ap.error("--dir must name a dedicated directory under each remote home")
    if args.action in ("up", "launch") and args.until and args.until < time.time() + 300:
        ap.error("allow at least five minutes before --until")
    if any(p and not Path(p).is_absolute() for p in (args.model, args.cache)):
        ap.error("--model and --cache must be absolute")
    here = Path(__file__).resolve().parent

    def check_files(host):
        script = "from pathlib import Path; from pair import fingerprint; print(fingerprint(Path('.')))"
        command = f"cd {shlex.quote(args.dir)} && python3 -B -c {shlex.quote(script)}"
        if checked(host, command) != fingerprint(here):
            raise RuntimeError(f"{host}: recipe differs; run prepare with a clean --dir")

    def stage(host):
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

    prepare_first = args.action in ("launch", "prepare")
    if prepare_first or args.action == "up":
        print(f"Head: {args.head}   Worker: {args.worker}   Profile: {args.profile}", flush=True)
        boot_ids = both(hosts, lambda h: checked(h, "cat /proc/sys/kernel/random/boot_id"))
        if boot_ids[0] == boot_ids[1]:
            raise RuntimeError("Both SSH names point to the same host. Supply two different Sparks.")
        if prepare_first:
            both(hosts, stage)
        both(hosts, check_files)
        if not args.nic and not args.hca:
            args.nic, args.hca, detected = discover(hosts, args.dir)
            args.nccl_hcas = args.nccl_hcas or detected
        else:
            args.nic = args.nic or "enp1s0f0np0"
            args.hca = args.hca or "rocep1s0f0"
        print(f"RoCE: {args.nic} on {args.hca}   NCCL: {args.nccl_hcas or args.hca}", flush=True)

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
        if task not in ("status", "logs", "fabric"):
            print(f"[{host}] {task.split()[0]} …", flush=True)
        if task == "download":
            subprocess.run([*SSH, "-n", host, f"{node} download"], check=True, timeout=timeout)
            return
        text = checked(host, f"{node} {task}", timeout)
        print(f"[{host}] {text}", flush=True)
        return text

    if prepare_first:
        both(hosts, lambda h: run(h, "pull", 3600))
        both(hosts, lambda h: run(h, "preflight"))
        if args.download:
            both(hosts, lambda h: run(h, "download", 86400))
        else:
            both(hosts, lambda h: run(h, "verify", 3600))
        both(hosts, lambda h: run(h, "check", 180))
        both(hosts, lambda h: run(h, "build", 1300))
        if args.action == "prepare":
            return
    elif args.action != "up":
        task = "stop" if args.action == "down" else args.action
        both(hosts, lambda h: run(h, task))
        return

    if args.until and args.until < time.time() + 300:
        raise RuntimeError("Less than five minutes remain before --until; skipping startup.")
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
        print("Loading weights on both Sparks. Waiting up to 20 minutes for the API …", flush=True)
        while time.monotonic() - started < 1200:
            if all(both(hosts, status)):
                ready = remote(args.head, "curl -fsS --max-time 4 http://127.0.0.1:8000/v1/models")
                if ready.returncode == 0 and '"dsv41"' in ready.stdout:
                    if args.action == "launch":
                        answer = ask(args.head, "What is 13 times 17? Reply with just the integer.")
                        if answer != "221":
                            raise RuntimeError(f"First request: expected 221, got {answer!r}")
                        print("First request: 13 × 17 = 221")
                    print(
                        f"Ready after {time.monotonic() - started:.1f}s on {args.head} "
                        "(http://127.0.0.1:8000/v1, model dsv41)"
                    )
                    print(f'python3 pair.py ask --head {args.head} --prompt "What is RoCE?"')
                    stop = ["python3", "pair.py", "down", "--head", args.head, "--worker", args.worker]
                    if args.dir != ap.get_default("dir"):
                        stop.extend(["--dir", args.dir])
                    if args.cache:
                        stop.extend(["--cache", args.cache])
                    print(shlex.join(stop))
                    return
            time.sleep(5)
        raise TimeoutError("TP2 did not become ready within 20 minutes")
    except BaseException:
        both(hosts, lambda h: remote(h, f"{node} stop {tag}"))
        raise


if __name__ == "__main__":
    main()
