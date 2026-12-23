"""Islands: DiLoCo-style training across machines that share no fast network.

Each island is one student (or one online trainer) training on its own data. Every --island-sync-steps
inner steps (or --island-sync-seconds) it uploads the change of its weights since it last synced,
then pulls the newest global weights if the coordinator has made them. The coordinator averages the
islands' changes (weighted by tokens, discounted by staleness), applies them with an outer optimizer
(Nesterov momentum, as in DiLoCo: lr 0.7, momentum 0.9) and publishes the next global version.

No island waits for another: a slow island's change is applied late (bounded staleness, older than
--max-staleness versions is dropped), an island that stops simply stops contributing, and one that
comes back pulls the newest global and continues. Every change is applied exactly once: an island's
delta is always taken against the weights it last pushed or pulled, never re-sent.

Store layout (a directory, an rsync/ssh target or an S3 bucket such as Cloudflare R2):
  global/LATEST.json                {"version": g, "key": ..., "sha256": ...}
  global/v000012.safetensors        fp32 parameters of version g
  deltas/<island>/00000007.safetensors + .json   one pushed change (bf16 by default) + its metadata
  islands/<island>.json             heartbeat (step, tokens/s)
  coord/state.json, coord/momentum.safetensors   outer optimizer state, for a restarted coordinator

S3 credentials come from the usual AWS environment/profile chain (R2: an access key pair and
ISLAND_S3_ENDPOINT=https://<account>.r2.cloudflarestorage.com); they are never on the command line
or in a log line.

    python -m myron.tether.islands coordinate --store s3://bucket/run1 --min-islands 2
    python -m myron.tether.islands status --store /data/islands/run1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

# ------------------------------------------------------------------------------------------------
# Stores
# ------------------------------------------------------------------------------------------------


class LocalStore:
    """A directory (local disk or a mounted share). Writes are atomic renames."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".part-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)

    def get(self, key: str) -> bytes | None:
        try:
            return (self.root / key).read_bytes()
        except FileNotFoundError:
            return None

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*")
                      if p.is_file() and not p.name.startswith(".part-") and ".parts" not in p.parts)

    def delete(self, key: str) -> None:
        try:
            (self.root / key).unlink()
        except FileNotFoundError:
            pass


class SshStore:
    """A directory on a coordinator host, reached with rsync over ssh (`ssh://host/abs/path`).

    rsync writes to a temporary name and renames, so readers never see half a file.
    """

    def __init__(self, host: str, root: str, ssh: str = "ssh"):
        self.host, self.root, self.ssh = host, root.rstrip("/"), ssh
        self._dirs: set[str] = set()

    def _sh(self, cmd: str, data: bytes | None = None) -> bytes:
        r = subprocess.run(shlex.split(self.ssh) + [self.host, cmd], input=data, capture_output=True, check=False, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"ssh store: {cmd.split()[0]} failed: {r.stderr.decode(errors='replace')[-300:]}")
        return r.stdout

    def put(self, key: str, data: bytes) -> None:
        d = os.path.dirname(f"{self.root}/{key}")
        if d not in self._dirs:
            self._sh(f"mkdir -p {shlex.quote(d)}")
            self._dirs.add(d)
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
            tmp = f.name
        try:
            r = subprocess.run(["rsync", "-q", "-e", self.ssh, tmp, f"{self.host}:{self.root}/{key}"], capture_output=True, check=False, timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(f"ssh store: rsync put failed: {r.stderr.decode(errors='replace')[-300:]}")
        finally:
            os.unlink(tmp)

    def get(self, key: str) -> bytes | None:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "x")
            r = subprocess.run(["rsync", "-q", "-e", self.ssh, f"{self.host}:{self.root}/{key}", dst], capture_output=True, check=False, timeout=3600)
            if r.returncode != 0:
                return None
            return Path(dst).read_bytes()

    def list(self, prefix: str) -> list[str]:
        out = self._sh(f"cd {shlex.quote(self.root)} 2>/dev/null && find {shlex.quote(prefix)} -type f ! -name '.*' 2>/dev/null || true")
        return sorted(x.strip().removeprefix("./") for x in out.decode().splitlines() if x.strip())

    def delete(self, key: str) -> None:
        self._sh(f"rm -f {shlex.quote(self.root + '/' + key)}")


class S3Store:
    """An S3-compatible bucket (Cloudflare R2: set ISLAND_S3_ENDPOINT). Credentials from the AWS chain."""

    def __init__(self, bucket: str, prefix: str, client: Any = None):
        if client is None:
            import boto3

            client = boto3.client("s3", endpoint_url=os.environ.get("ISLAND_S3_ENDPOINT") or None)
        self.c, self.bucket, self.prefix = client, bucket, prefix.strip("/")

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes) -> None:
        self.c.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def get(self, key: str) -> bytes | None:
        try:
            return self.c.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()
        except Exception as exc:  # NoSuchKey and friends
            if "NoSuchKey" in type(exc).__name__ or "NoSuchKey" in str(exc) or "404" in str(exc):
                return None
            raise

    def list(self, prefix: str) -> list[str]:
        out, token = [], None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": self._k(prefix)}
            if token:
                kw["ContinuationToken"] = token
            r = self.c.list_objects_v2(**kw)
            cut = len(self.prefix) + 1 if self.prefix else 0
            out.extend(o["Key"][cut:] for o in r.get("Contents", []))
            if not r.get("IsTruncated"):
                return sorted(out)
            token = r.get("NextContinuationToken")

    def delete(self, key: str) -> None:
        self.c.delete_object(Bucket=self.bucket, Key=self._k(key))


class HttpStore:
    """A store served over HTTP(S) by `islands serve` (for machines that only reach each other through
    an HTTPS port proxy). The token travels in the X-Tether-Token header, from ISLAND_STORE_TOKEN."""

    def __init__(self, url: str, token: str = ""):
        self.url = url.rstrip("/")
        self.headers = {"X-Tether-Token": token} if token else {}

    def _req(self, method: str, path: str, data: bytes | None = None, timeout: float = 3600) -> bytes | None:
        import urllib.error
        import urllib.parse
        import urllib.request

        p, _, q = path.partition("?")
        url = self.url + "/" + urllib.parse.quote(p) + ("?" + q if q else "")
        req = urllib.request.Request(url, method=method, data=data, headers=self.headers)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if attempt == 5:
                    raise
            except OSError:
                if attempt == 5:
                    raise
            time.sleep(2.0 * (attempt + 1))
        return None

    PART = 128 << 20  # port proxies cap request bodies: upload in parts, the server joins them

    def put(self, key: str, data: bytes) -> None:
        n = max(1, -(-len(data) // self.PART))
        tag = hashlib.sha256(data[:1 << 20] + str(len(data)).encode()).hexdigest()[:16]
        for i in range(n):
            path = f"p/{key}?part={i}&parts={n}&tag={tag}"
            chunk = data[i * self.PART : (i + 1) * self.PART]
            if not self._curl_put(path, chunk):
                self._req("PUT", path, chunk)

    def _curl_put(self, path: str, chunk: bytes) -> bool:
        """Upload with curl when it is there: through HTTPS port proxies it negotiates HTTP/2 and
        uploads ~4x faster than urllib's HTTP/1.1 (measured 18 vs 4.6 MB/s). The token goes in a
        header file, not on the command line."""
        import shutil
        import urllib.parse

        if not shutil.which("curl"):
            return False
        p, _, q = path.partition("?")
        url = self.url + "/" + urllib.parse.quote(p) + ("?" + q if q else "")
        with tempfile.TemporaryDirectory() as td:
            body, hdr = os.path.join(td, "b"), os.path.join(td, "h")
            with open(body, "wb") as f:
                f.write(chunk)
            with open(hdr, "w") as f:
                f.writelines(f"{k}: {v}\n" for k, v in self.headers.items())
            for attempt in range(6):
                r = subprocess.run(["curl", "-sf", "-X", "PUT", "-H", "@" + hdr, "--data-binary", "@" + body, url],
                                   capture_output=True, timeout=3600, check=False)
                if r.returncode == 0:
                    return True
                time.sleep(2.0 * (attempt + 1))
        return False

    def get(self, key: str) -> bytes | None:
        return self._req("GET", "o/" + key)

    def list(self, prefix: str) -> list[str]:
        return json.loads(self._req("GET", "l/" + prefix) or b"[]")

    def delete(self, key: str) -> None:
        self._req("DELETE", "o/" + key)


def serve_store(root: str, host: str, port: int, token: str = ""):
    """Serve a LocalStore directory: GET/PUT/DELETE /o/<key>, GET /l/<prefix> (JSON list)."""
    import urllib.parse
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    store = LocalStore(root)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            return

        def _key(self) -> tuple[str, str] | None:
            if token and self.headers.get("X-Tether-Token", "") != token:
                self._send(403, b"forbidden")
                return None
            path = urllib.parse.unquote(self.path.split("?", 1)[0]).lstrip("/")
            self.query = urllib.parse.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            kind, _, key = path.partition("/")
            if ".." in key.split("/"):
                self._send(400, b"bad key")
                return None
            return kind, key

        def _send(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            k = self._key()
            if k is None:
                return
            if k[0] == "l":
                return self._send(200, json.dumps(store.list(k[1])).encode())
            data = store.get(k[1])
            self._send(404, b"") if data is None else self._send(200, data)

        def do_PUT(self):
            k = self._key()
            if k is None:
                return
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n)
            if len(body) != n:  # a client that died mid-upload must not leave a short object
                return self._send(400, b"short body")
            if k[0] == "p":
                part, parts = int(self.query["part"][0]), int(self.query["parts"][0])
                tag = self.query.get("tag", ["x"])[0]
                pdir = Path(root) / ".parts" / (k[1].replace("/", "__") + "." + tag)
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{part:06d}").write_bytes(body)
                have = sorted(pdir.iterdir())
                if len(have) == parts:
                    store.put(k[1], b"".join(p.read_bytes() for p in have))
                    for p in have:
                        p.unlink()
                    pdir.rmdir()
                return self._send(200, b"ok")
            store.put(k[1], body)
            self._send(200, b"ok")

        def do_DELETE(self):
            k = self._key()
            if k is None:
                return
            store.delete(k[1])
            self._send(200, b"ok")

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv


def open_store(url: str):
    if url.startswith(("http://", "https://")):
        return HttpStore(url, os.environ.get("ISLAND_STORE_TOKEN", ""))
    if url.startswith("s3://"):
        rest = url[5:]
        bucket, _, prefix = rest.partition("/")
        return S3Store(bucket, prefix)
    if url.startswith("ssh://"):
        rest = url[6:]
        host, _, path = rest.partition("/")
        return SshStore(host, "/" + path)
    return LocalStore(url.removeprefix("file://"))


# ------------------------------------------------------------------------------------------------
# Tensor helpers
# ------------------------------------------------------------------------------------------------

def params_of(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p for n, p in model.named_parameters()}


def pack(tensors: dict[str, torch.Tensor], dtype: torch.dtype | None = None) -> bytes:
    return st_save({k: (v.detach().to(dtype) if dtype else v.detach()).cpu().contiguous() for k, v in tensors.items()})


def unpack(data: bytes) -> dict[str, torch.Tensor]:
    return st_load(data)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gkey(v: int) -> str:
    return f"global/v{v:06d}.safetensors"


def read_latest(store) -> dict[str, Any] | None:
    raw = store.get("global/LATEST.json")
    return json.loads(raw) if raw else None


def ukey(v: int) -> str:
    return f"global/u{v:06d}.safetensors"


def publish_global(store, version: int, params: dict[str, torch.Tensor], extra: dict[str, Any] | None = None,
                   update: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    """Write version `version`: full FP32 weights (for joiners) and, when given, the update from the
    previous version (what syncing islands download; half the bytes in BF16)."""
    data = pack(params, torch.float32)
    store.put(gkey(version), data)
    usha = None
    if update is not None:
        ub = pack(update)
        store.put(ukey(version), ub)
        usha = sha256(ub)
    latest = {"version": version, "key": gkey(version), "sha256": sha256(data), "update_sha256": usha,
              "time": time.time(), **(extra or {})}
    store.put("global/LATEST.json", json.dumps(latest).encode())
    return latest


def fetch_global(store, latest: dict[str, Any]) -> dict[str, torch.Tensor]:
    data = store.get(latest["key"])
    if data is None or sha256(data) != latest["sha256"]:
        raise RuntimeError(f"global v{latest['version']} missing or corrupt in the store")
    return unpack(data)


class FlatFile:
    """FP32 tensors in one flat file on local disk, written and read one tensor at a time, so an
    island keeps its last global and its push snapshot out of host RAM (small-RAM GPU boxes)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.index: dict[str, tuple[int, tuple[int, ...]]] = {}

    def write(self, items) -> None:
        import numpy as np

        tmp = self.path.with_suffix(".part")
        off = 0
        index = {}
        with open(tmp, "wb") as f:
            for k, t in items:
                a = t.detach().float().cpu().contiguous().numpy()
                f.write(a.tobytes())
                index[k] = (off, tuple(a.shape))
                off += a.size
        os.replace(tmp, self.path)
        self.index = index
        _ = np  # keep numpy imported once

    def get(self, k: str) -> torch.Tensor:
        import numpy as np

        off, shape = self.index[k]
        n = int(np.prod(shape)) if shape else 1
        mm = np.memmap(self.path, dtype=np.float32, mode="r", offset=off * 4, shape=(n,))
        return torch.from_numpy(np.array(mm)).reshape(shape)

    def keys(self):
        return self.index.keys()


# ------------------------------------------------------------------------------------------------
# Island (client) side
# ------------------------------------------------------------------------------------------------


class IslandClient:
    """Push this island's change, pull the newest global. Rank 0 of an island calls this."""

    def __init__(self, store, island_id: str, *, delta_dtype: torch.dtype = torch.bfloat16,
                 wait_seconds: float = 0.0, poll_seconds: float = 5.0, bootstrap: bool = False,
                 join_timeout: float = 3600.0, cache_dir: str | Path | None = None):
        self.store = store
        self.island = island_id
        self.delta_dtype = delta_dtype
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds
        self.bootstrap = bootstrap
        self.join_timeout = join_timeout
        self.ref: dict[str, torch.Tensor] | None = None  # weights the next delta is taken against (CPU fp32)
        self.global_copy: dict[str, torch.Tensor] | None = None  # the last global pulled (CPU fp32)
        self._bg = None  # background sync thread
        self._bg_result: dict[str, Any] | None = None
        self._snap: dict[str, torch.Tensor] | FlatFile | None = None
        # With a cache dir the last global and the push snapshot live on local disk, not in RAM.
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_version = -1  # global version this island's lineage last pulled
        existing = [k for k in store.list(f"deltas/{island_id}/") if k.endswith(".json")]
        self.seq = 1 + max([int(Path(k).stem) for k in existing], default=-1)
        self.last_sync_t = time.monotonic()
        self.tokens_since = 0
        self.steps_since = 0

    def _set_global_copy(self, items: dict[str, torch.Tensor]) -> None:
        if self.cache_dir is None:
            self.global_copy = dict(items)
            return
        ff = FlatFile(self.cache_dir / "global.f32")
        ff.write(items.items())
        self.global_copy = ff

    def _global_items(self):
        gc = self.global_copy
        for k in list(gc.keys()):
            yield k, (gc.get(k) if isinstance(gc, FlatFile) else gc[k].clone())

    def join(self, model: torch.nn.Module) -> int:
        """Load the newest global into `model` (or publish v0 from it when bootstrapping an empty store)."""
        t0 = time.monotonic()
        while True:
            latest = read_latest(self.store)
            if latest is not None:
                self._load(model, latest)
                return latest["version"]
            if self.bootstrap:
                own = {k: p.detach().float().cpu().clone() for k, p in params_of(model).items()}
                publish_global(self.store, 0, own, {"bootstrap": self.island})
                # No need to download what we sent.
                self._set_global_copy(own)
                self.ref = dict(own)
                self.base_version = 0
                return 0
            if time.monotonic() - t0 > self.join_timeout:
                raise TimeoutError("no global weights in the island store")
            time.sleep(self.poll_seconds)

    def _newest(self, latest: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The global weights of `latest`: our copy plus the BF16 updates since our base when the store
        still has them all, else the full FP32 file."""
        v = int(latest["version"])
        if self.ref is not None and self.global_copy is not None and self.base_version >= 0 and v > self.base_version:
            w = dict(self._global_items())
            ok = True
            for u in range(self.base_version + 1, v + 1):
                blob = self.store.get(ukey(u))
                if blob is None:
                    ok = False
                    break
                for k, d in unpack(blob).items():
                    if k in w:
                        w[k].add_(d.float())
            if ok:
                return w
        return {k: t.float() for k, t in fetch_global(self.store, latest).items()}

    @torch.no_grad()
    def _load(self, model: torch.nn.Module, latest: dict[str, Any], carry: dict[str, torch.Tensor] | None = None) -> None:
        g = self._newest(latest)
        own = params_of(model)
        missing = [k for k in own if k not in g]
        if missing:
            raise RuntimeError(f"global v{latest['version']} lacks {len(missing)} parameters (e.g. {missing[0]})")
        for k, p in own.items():
            src = g[k] if carry is None else g[k] + carry[k]
            p.data.copy_(src.to(p.device, p.dtype))
        gf = {k: g[k].float() for k in own}
        self._set_global_copy(gf)
        self.ref = dict(gf)
        self.base_version = int(latest["version"])

    @torch.no_grad()
    def rejoin(self, model: torch.nn.Module, step: int = 0, merge_tokens_per_step: float = 0.0) -> dict[str, Any]:
        """Come back after a restart without throwing away local progress.

        `model` holds the island's own resumed weights. Its last pushes all sit on one base version;
        the weights it last pushed are that global plus those deltas. Push what changed since then
        (a delta on the old base, applied with the usual staleness rule), then pull the newest
        global. Falls back to join() for an island that never pushed or whose base is gone.
        """
        metas = sorted((json.loads(self.store.get(k) or b"{}") for k in self.store.list(f"deltas/{self.island}/")
                        if k.endswith(".json")), key=lambda m: m.get("seq", -1))
        metas = [m for m in metas if m]
        if not metas and not (merge_tokens_per_step > 0 and read_latest(self.store) is not None):
            return {"rejoined": False, "joined": self.join(model)}
        if not metas:
            # Never pushed to this store, but trained elsewhere: merge toward our weights, weighted as
            # `step` steps of `merge_tokens_per_step` tokens.
            metas = [{"base_version": -1, "tokens": merge_tokens_per_step * max(1, step), "steps": max(1, step), "step": 0}]
        base = int(metas[-1]["base_version"])
        last = metas[-1]
        per_step = float(last.get("tokens", 0)) / max(1, int(last.get("steps", 1)))
        # Credit the steps since the last push with tokens, so the coordinator weighs this delta fairly.
        self.tokens_since = int(per_step * max(0, step - int(last.get("step", step))))
        self.steps_since = max(1, step - int(last.get("step", step)))
        gblob = self.store.get(gkey(base))
        merge = False
        if gblob is None:
            # The base was collected. Push the island's whole difference from the newest global: the
            # coordinator moves the global toward this island's weights by the usual weighted step.
            latest = read_latest(self.store)
            if latest is None:
                return {"rejoined": False, "joined": self.join(model)}
            base = int(latest["version"])
            gblob = self.store.get(gkey(base))
            metas = []
            merge = True
        g = {k: v.float() for k, v in unpack(gblob).items()}
        ref = {k: v.clone() for k, v in g.items()}
        for m in metas:
            if int(m["base_version"]) != base:
                continue
            blob = self.store.get(f"deltas/{self.island}/{int(m['seq']):08d}.safetensors")
            if blob is None:  # consumed and collected: its content is in a later global already
                continue
            for k, d in unpack(blob).items():
                if k in ref:
                    ref[k].add_(d.float())
        self.base_version = base
        self._set_global_copy(g)
        self.ref = ref
        del g
        # Push through the per-tensor path (the plain sync holds several FP32 copies: too much for a
        # 23 GB host), without waiting for a new global.
        wait, self.wait_seconds = self.wait_seconds, 0.0
        self.sync_async(model, step, {"rejoin": True})
        self._bg.join()
        res = self.finish_async(model) or {}
        res["merge"] = merge
        self.wait_seconds = wait
        latest = read_latest(self.store)
        if latest is not None and int(latest["version"]) > self.base_version:
            self._load(model, latest)
        return {"rejoined": True, "pushed_on_base": base, **res, "base_version": self.base_version}

    def pull(self, model: torch.nn.Module) -> int | None:
        """Load a newer global if there is one (no push). Returns its version."""
        latest = read_latest(self.store)
        if latest is not None and int(latest["version"]) > self.base_version:
            self._load(model, latest)
            return int(latest["version"])
        return None

    def note(self, tokens: int) -> None:
        self.tokens_since += int(tokens)
        self.steps_since += 1

    def due(self, sync_steps: int, sync_seconds: float) -> bool:
        if sync_steps > 0 and self.steps_since >= sync_steps:
            return True
        return sync_seconds > 0 and self.steps_since > 0 and (time.monotonic() - self.last_sync_t) >= sync_seconds

    @torch.no_grad()
    def sync(self, model: torch.nn.Module, step: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Push the delta since the last sync; pull a newer global when there is one (waiting up to
        `wait_seconds` for it). Returns what happened."""
        assert self.ref is not None, "join() first"
        own = params_of(model)
        cur = {k: p.detach().float().cpu().clone() for k, p in own.items()}
        delta = {k: cur[k] - self.ref[k] for k in own}
        blob = pack(delta, self.delta_dtype)
        key = f"deltas/{self.island}/{self.seq:08d}"
        meta = {"island": self.island, "seq": self.seq, "base_version": self.base_version, "tokens": self.tokens_since,
                "steps": self.steps_since, "step": step, "sha256": sha256(blob), "time": time.time(), **(extra or {})}
        self.store.put(key + ".safetensors", blob)
        self.store.put(key + ".json", json.dumps(meta).encode())  # metadata last: the commit marker
        self.seq += 1
        # The next delta continues from here unless a newer global replaces the weights below.
        # Keep the pushed weights exactly as the coordinator will see them (rounded to delta_dtype).
        self.ref = {k: self.ref[k] + delta[k].to(self.delta_dtype).float() for k in own}
        self.tokens_since = 0
        self.steps_since = 0
        self.last_sync_t = time.monotonic()
        pulled = None
        t0 = time.monotonic()
        while True:
            latest = read_latest(self.store)
            if latest is not None and int(latest["version"]) > self.base_version:
                self._load(model, latest)
                pulled = int(latest["version"])
                break
            if time.monotonic() - t0 >= self.wait_seconds:
                break
            time.sleep(self.poll_seconds)
        self.store.put(f"islands/{self.island}.json", json.dumps({"island": self.island, "step": step,
                                                                    "base_version": self.base_version, "time": time.time(),
                                                                    **(extra or {})}).encode())
        return {"pushed": meta["seq"], "pulled": pulled, "base_version": self.base_version,
                "delta_bytes": len(blob), "sync_s": round(time.monotonic() - self.last_sync_t, 2)}


def _start_async(client: IslandClient, model: torch.nn.Module, step: int, extra: dict[str, Any] | None = None) -> bool:
    """Push in the background while training goes on; `_finish_async` applies a newer global as
    global + (weights now - weights at the push), so local progress made during the sync is kept."""
    import threading

    if client._bg is not None:
        return False
    own = params_of(model)
    delta: dict[str, torch.Tensor] = {}

    def snapshots():
        for k, p in own.items():  # one tensor at a time: small-RAM hosts
            cur = p.detach().float().cpu().clone()
            d = (cur - client.ref[k]).to(client.delta_dtype)
            delta[k] = d
            client.ref[k] = client.ref[k] + d.float()  # what the coordinator will see; rounding is fed back
            yield k, cur

    if client.cache_dir is not None:
        ff = FlatFile(client.cache_dir / "snap.f32")
        ff.write(snapshots())
        client._snap = ff
    else:
        client._snap = dict(snapshots())
    tokens, steps = client.tokens_since, client.steps_since
    client.tokens_since = 0
    client.steps_since = 0
    client.last_sync_t = time.monotonic()
    seq = client.seq
    client.seq += 1

    def work():
        t0 = time.monotonic()
        blob = pack(delta)
        key = f"deltas/{client.island}/{seq:08d}"
        meta = {"island": client.island, "seq": seq, "base_version": client.base_version, "tokens": tokens,
                "steps": steps, "step": step, "sha256": sha256(blob), "time": time.time(), **(extra or {})}
        client.store.put(key + ".safetensors", blob)
        client.store.put(key + ".json", json.dumps(meta).encode())
        t_push = time.monotonic() - t0
        newest = None
        while time.monotonic() - t0 < client.wait_seconds + t_push:
            latest = read_latest(client.store)
            if latest is not None and int(latest["version"]) > client.base_version:
                newest = (latest, client._newest(latest))
                break
            time.sleep(client.poll_seconds)
        client._bg_result = {"pushed": seq, "push_s": round(t_push, 1), "delta_bytes": len(blob), "newest": newest,
                             "sync_s": round(time.monotonic() - t0, 1)}

    client._bg = threading.Thread(target=work, daemon=True)
    client._bg.start()
    return True


@torch.no_grad()
def _finish_async(client: IslandClient, model: torch.nn.Module) -> dict[str, Any] | None:
    if client._bg is None or client._bg.is_alive():
        return None
    client._bg.join()
    client._bg = None
    res, client._bg_result = client._bg_result or {}, None
    newest = res.pop("newest", None)
    if newest is not None:
        latest, g = newest
        own = params_of(model)
        snap = client._snap
        for k, p in own.items():
            # Keep what this island learned while the sync ran, on top of the new global. That progress
            # is in the weights but not in ref, so it goes into the next delta.
            s = snap.get(k) if isinstance(snap, FlatFile) else snap[k]
            p.data.copy_((g[k] + (p.detach().float().cpu() - s)).to(p.device, p.dtype))
            client.ref[k] = g[k]
        client._set_global_copy(g)
        client.base_version = int(latest["version"])
        res["pulled"] = client.base_version
    else:
        res["pulled"] = None
    client._snap = None
    res["base_version"] = client.base_version
    return res


IslandClient.sync_async = _start_async
IslandClient.finish_async = _finish_async


# ------------------------------------------------------------------------------------------------
# Coordinator
# ------------------------------------------------------------------------------------------------


class OuterNesterov:
    """DiLoCo's outer step: g = -(weighted mean of island deltas); m = mu*m + g; w -= lr*(mu*m + g)."""

    def __init__(self, lr: float = 0.7, momentum: float = 0.9):
        self.lr, self.mu = lr, momentum
        self.m: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, w: dict[str, torch.Tensor], outer_grad: dict[str, torch.Tensor]) -> None:
        for k, g in outer_grad.items():
            m = self.m.get(k)
            if m is None:
                m = torch.zeros_like(g)
                self.m[k] = m
            m.mul_(self.mu).add_(g)
            w[k].sub_(self.lr * (g + self.mu * m))


def aggregate(deltas: list[tuple[dict[str, torch.Tensor], float]]) -> dict[str, torch.Tensor]:
    """Weighted mean of deltas (weights need not sum to one)."""
    tot = sum(w for _, w in deltas)
    out: dict[str, torch.Tensor] = {}
    for d, w in deltas:
        for k, v in d.items():
            acc = out.get(k)
            if acc is None:
                out[k] = v.float() * (w / tot)
            else:
                acc.add_(v.float(), alpha=w / tot)
    return out


class Coordinator:
    def __init__(self, store, *, outer_lr: float = 0.7, momentum: float = 0.9, min_islands: int = 1,
                 round_timeout: float = 1800.0, max_staleness: int = 4, staleness_decay: float = 0.5,
                 keep_globals: int = 6, poll_seconds: float = 10.0):
        self.store = store
        self.opt = OuterNesterov(outer_lr, momentum)
        self.min_islands = min_islands
        self.round_timeout = round_timeout
        self.max_staleness = max_staleness
        self.staleness_decay = staleness_decay
        self.keep_globals = keep_globals
        self.poll_seconds = poll_seconds
        self.consumed: dict[str, int] = {}  # island -> highest delta seq applied
        self.version = -1
        self.w: dict[str, torch.Tensor] | None = None
        self.log: list[dict[str, Any]] = []
        self._resume()

    def _resume(self) -> None:
        st = self.store.get("coord/state.json")
        latest = read_latest(self.store)
        if latest is None:
            return
        self.w = {k: v.float().clone() for k, v in fetch_global(self.store, latest).items()}
        self.version = int(latest["version"])
        if st:
            s = json.loads(st)
            if int(s.get("version", -1)) == self.version:
                self.consumed = {k: int(v) for k, v in s.get("consumed", {}).items()}
                mom = self.store.get("coord/momentum.safetensors")
                if mom:
                    self.opt.m = {k: v.float().clone() for k, v in unpack(mom).items()}
            else:
                # The state file is from an older version than LATEST (crash between the two writes):
                # deltas applied into LATEST are those with seq <= the ones recorded in LATEST itself.
                self.consumed = {k: int(v) for k, v in (latest.get("consumed") or {}).items()}

    def pending(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for k in self.store.list("deltas/"):
            if not k.endswith(".json"):
                continue
            parts = k.split("/")
            island, seq = parts[1], int(Path(parts[2]).stem)
            if seq <= self.consumed.get(island, -1):
                continue
            meta = json.loads(self.store.get(k) or b"{}")
            if meta:
                out.setdefault(island, []).append(meta)
        for v in out.values():
            v.sort(key=lambda m: m["seq"])
        return out

    def ready(self, pend: dict[str, list[dict[str, Any]]], since: float) -> bool:
        if not pend:
            return False
        if len(pend) >= self.min_islands:
            return True
        return time.monotonic() - since >= self.round_timeout

    @torch.no_grad()
    def round(self, pend: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        assert self.w is not None, "no global weights yet (an island bootstraps v0)"
        parts: list[tuple[dict[str, torch.Tensor], float]] = []
        used, dropped = {}, {}
        for island, metas in pend.items():
            summed: dict[str, torch.Tensor] | None = None
            tokens = 0.0
            weight = 0.0
            for m in metas:
                stale = self.version - int(m["base_version"])
                self.consumed[island] = max(self.consumed.get(island, -1), int(m["seq"]))
                if stale > self.max_staleness:
                    dropped[f"{island}/{m['seq']}"] = stale
                    continue
                blob = self.store.get(f"deltas/{island}/{int(m['seq']):08d}.safetensors")
                if blob is None or sha256(blob) != m["sha256"]:
                    dropped[f"{island}/{m['seq']}"] = "corrupt"
                    continue
                d = unpack(blob)
                if summed is None:
                    summed = {k: v.float() for k, v in d.items()}
                else:
                    for k, v in d.items():
                        summed[k].add_(v.float())
                t = max(1.0, float(m.get("tokens", 1)))
                tokens += t
                weight += t * (self.staleness_decay ** max(0, stale))
            if summed is not None:
                # One island's consecutive pushes are pieces of one trajectory: their sum is its change.
                parts.append((summed, weight))
                used[island] = {"seqs": [m["seq"] for m in metas], "tokens": tokens, "weight": round(weight, 1)}
        if parts:
            mean = aggregate(parts)
            outer_grad = {k: -v for k, v in mean.items() if k in self.w}
            self.opt.step(self.w, outer_grad)
        self.version += 1
        publish_global(self.store, self.version, self.w, {"consumed": self.consumed, "used": used})
        self.store.put("coord/momentum.safetensors", pack(self.opt.m, torch.float32) if self.opt.m else pack({"_": torch.zeros(1)}))
        self.store.put("coord/state.json", json.dumps({"version": self.version, "consumed": self.consumed}).encode())
        self._gc()
        rec = {"version": self.version, "used": used, "dropped": dropped, "time": time.time()}
        self.log.append(rec)
        return rec

    def _gc(self) -> None:
        for k in self.store.list("global/"):
            if k.endswith(".safetensors"):
                v = int(Path(k).stem[1:])
                keep = self.keep_globals  # full globals too: a restarted island rebuilds its base from one
                if v <= self.version - keep:
                    self.store.delete(k)
        for k in self.store.list("deltas/"):
            parts = k.split("/")
            if len(parts) == 3:
                seq = int(Path(parts[2]).stem.split(".")[0])
                if seq <= self.consumed.get(parts[1], -1) - 2:
                    self.store.delete(k)

    def run(self, max_rounds: int = 0) -> None:
        since = time.monotonic()
        while self.w is None:
            self._resume()
            if self.w is None:
                time.sleep(self.poll_seconds)
        rounds = 0
        while True:
            pend = self.pending()
            if self.ready(pend, since):
                rec = self.round(pend)
                print(f"[coord] v{rec['version']} used={json.dumps(rec['used'])} dropped={rec['dropped']}", flush=True)
                since = time.monotonic()
                rounds += 1
                if max_rounds and rounds >= max_rounds:
                    return
            else:
                time.sleep(self.poll_seconds)


def status(store) -> dict[str, Any]:
    latest = read_latest(store)
    hb = {}
    for k in store.list("islands/"):
        hb[Path(k).stem] = json.loads(store.get(k) or b"{}")
    pend = {}
    for k in store.list("deltas/"):
        if k.endswith(".json"):
            pend.setdefault(k.split("/")[1], []).append(int(Path(k).stem))
    return {"latest": {k: v for k, v in (latest or {}).items() if k != "consumed"}, "islands": hb, "deltas_in_store": pend}


def init_from_checkpoint(store, ckpt: str) -> dict[str, Any]:
    from safetensors.torch import load_file

    sd = load_file(str(Path(ckpt) / "model.safetensors") if Path(ckpt).is_dir() else ckpt)
    return publish_global(store, 0, {k: v.float() for k, v in sd.items()}, {"init": Path(ckpt).name})


def export_checkpoint(store, cfg_json: str, out: str) -> dict[str, Any]:
    """Write the newest global as a Tether checkpoint dir (config.json + model.safetensors in the
    inference format of save_tether_checkpoint), for loaders that read trained checkpoints."""
    from myron.tether.model import Qwen4TetherConfig, Qwen4TetherModel
    from myron.tether.train import save_tether_checkpoint

    latest = read_latest(store)
    if latest is None:
        raise SystemExit("no global weights in the store")
    raw = json.loads(Path(cfg_json).read_text())
    cfg = Qwen4TetherConfig.from_dict(raw.get("cfg", raw))
    model = Qwen4TetherModel(cfg).float()
    g = fetch_global(store, latest)
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in g.items()}, strict=False)
    if unexpected or [k for k in missing if k in dict(model.named_parameters())]:
        raise SystemExit(f"global does not match the config: missing={missing[:3]} unexpected={unexpected[:3]}")
    meta = {"global_version": int(latest["version"]), "used": latest.get("used"), "time": latest.get("time")}
    save_tether_checkpoint(model, Path(out), int(latest["version"]), meta)
    return {"out": out, **meta}


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coordinate", help="run the outer loop")
    c.add_argument("--store", required=True)
    c.add_argument("--outer-lr", type=float, default=0.7)
    c.add_argument("--outer-momentum", type=float, default=0.9)
    c.add_argument("--min-islands", type=int, default=1, help="start a round once this many islands pushed")
    c.add_argument("--round-timeout", type=float, default=1800.0, help="or this many seconds after the last round")
    c.add_argument("--max-staleness", type=int, default=4)
    c.add_argument("--staleness-decay", type=float, default=0.5)
    c.add_argument("--keep-globals", type=int, default=6)
    c.add_argument("--poll-seconds", type=float, default=10.0)
    c.add_argument("--max-rounds", type=int, default=0)
    sv = sub.add_parser("serve", help="serve a store directory over HTTP (token from ISLAND_STORE_TOKEN)")
    sv.add_argument("--dir", required=True)
    sv.add_argument("--listen", default="127.0.0.1:18082")
    ex = sub.add_parser("export", help="write the newest global as a Tether checkpoint dir")
    ex.add_argument("--store", required=True)
    ex.add_argument("--config", required=True, help="config.json of a Tether checkpoint, or a teacher's info.json")
    ex.add_argument("--out", required=True)
    s = sub.add_parser("status")
    s.add_argument("--store", required=True)
    i = sub.add_parser("init", help="publish v0 from a checkpoint (dir with model.safetensors, FP32 or BF16)")
    i.add_argument("--store", required=True)
    i.add_argument("--from", dest="src", required=True)
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.cmd == "serve":
        host, port = a.listen.rsplit(":", 1)
        srv = serve_store(a.dir, host, int(port), os.environ.get("ISLAND_STORE_TOKEN", ""))
        print(f"[islands] serving {a.dir} on {a.listen}", flush=True)
        srv.serve_forever()
        return
    store = open_store(a.store)
    if a.cmd == "coordinate":
        Coordinator(store, outer_lr=a.outer_lr, momentum=a.outer_momentum, min_islands=a.min_islands,
                    round_timeout=a.round_timeout, max_staleness=a.max_staleness, staleness_decay=a.staleness_decay,
                    keep_globals=a.keep_globals, poll_seconds=a.poll_seconds).run(a.max_rounds)
    elif a.cmd == "export":
        print(json.dumps(export_checkpoint(store, a.config, a.out), default=str))
    elif a.cmd == "status":
        print(json.dumps(status(store), indent=1))
    elif a.cmd == "init":
        print(json.dumps({k: v for k, v in init_from_checkpoint(store, a.src).items() if k != "consumed"}))


if __name__ == "__main__":
    main()
