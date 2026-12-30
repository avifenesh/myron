"""GGUF export through llama.cpp's converter, importance matrix and quantizer."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_TAG = "v1.2.0"
LLAMA_CPP_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
TOOLS = ("llama-quantize", "llama-imatrix", "llama-perplexity", "llama-simple")
IMATRIX_CTX, IMATRIX_CHUNKS = 512, 128


def _run(argv, **kw):
    proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-4000:]
        raise RuntimeError(f"{Path(str(argv[0])).name} failed ({proc.returncode}):\n{tail}")
    return proc.stdout + proc.stderr


def _cmake():
    """The system cmake, or the one the `cmake` Python package ships (part of the export extra)."""
    found = shutil.which("cmake")
    if found:
        return found
    try:
        import cmake
        return str(Path(cmake.CMAKE_BIN_DIR) / "cmake")
    except ImportError:
        raise RuntimeError("Building llama.cpp needs cmake: install it or pip install cmake") from None


def ensure_llama_cpp(root=None):
    """A llama.cpp checkout with the tools built (CUDA when nvcc exists). Returns (root, bin_dir, commit).

    Myron's own checkout in ~/.cache is kept at the pinned commit, with tools built from it. A checkout named by the
    caller or by MYRON_LLAMA_CPP is used as it is; `commit` says what that is."""
    named = root or os.environ.get("MYRON_LLAMA_CPP")
    root = Path(named or Path.home() / ".cache/myron/llama.cpp").expanduser()
    git = ["git", "-C", root]
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--quiet", LLAMA_CPP_REPO, root])
        _run([*git, "checkout", "--quiet", LLAMA_CPP_COMMIT])
    commit = _run([*git, "rev-parse", "HEAD"]).split()[0]
    if not named and commit != LLAMA_CPP_COMMIT:
        _run([*git, "fetch", "--quiet", "origin", LLAMA_CPP_COMMIT])
        _run([*git, "checkout", "--quiet", LLAMA_CPP_COMMIT])
        shutil.rmtree(root / ".venv-convert", ignore_errors=True)  # its packages are the old commit's pins
        commit = LLAMA_CPP_COMMIT
    bin_dir = root / "build" / "bin"
    # Written when a build is complete: tools that exist can be left from another commit or a build that broke off.
    built_from = bin_dir / "myron-built-from"
    ready = all((bin_dir / t).exists() for t in TOOLS)
    if ready and named:
        # Only the tools themselves know what they were built from: "version: 1.2.0 (build 13368, commit 7b923e60a)".
        said = re.search(r"version:.*?\b([0-9a-f]{7,40})\)", _run([bin_dir / "llama-perplexity", "--version"]))
        if said and not commit.startswith(said.group(1)):
            commit = f"{said.group(1)} (tools), {commit} (checkout)"
    elif not ready or not built_from.exists() or built_from.read_text() != commit:
        cuda = "ON" if shutil.which("nvcc") else "OFF"
        cmake = _cmake()
        _run([cmake, "-S", root, "-B", root / "build", f"-DGGML_CUDA={cuda}", "-DCMAKE_BUILD_TYPE=Release",
              "-DLLAMA_CURL=OFF"])
        _run([cmake, "--build", root / "build", "--config", "Release", "-j", str(os.cpu_count() or 4),
              "--target", *TOOLS])
        built_from.write_text(commit)
    return root, bin_dir, commit


def converter_python(root):
    """A Python for convert_hf_to_gguf.py with llama.cpp's own pins (they differ from Myron's:
    transformers 4.x and a CPU torch), kept in a virtual environment inside the checkout."""
    root = Path(root)
    py = root / ".venv-convert" / "bin" / "python"
    if not py.exists():
        req = root / "requirements" / "requirements-convert_hf_to_gguf.txt"
        uv = shutil.which("uv")
        try:
            if uv:
                _run([uv, "venv", "-q", "--python", "3.12", root / ".venv-convert"])
                _run([uv, "pip", "install", "-q", "--python", py, "-r", req], cwd=root / "requirements")
            else:
                _run([sys.executable, "-m", "venv", root / ".venv-convert"])
                _run([py, "-m", "pip", "install", "-q", "-r", req], cwd=root / "requirements")
        except BaseException:
            # A Python without its packages would pass for a complete environment in every later run.
            shutil.rmtree(root / ".venv-convert", ignore_errors=True)
            raise
    return py


def convert(root, source, out_file, python=None):
    """BF16 GGUF from a Hugging Face checkpoint directory."""
    python = python or converter_python(root)
    start = time.perf_counter()
    _run([python, Path(root) / "convert_hf_to_gguf.py", source, "--outfile", out_file, "--outtype", "bf16"])
    return round(time.perf_counter() - start, 1)


def imatrix(bin_dir, base_gguf, text_file, out_file, *, ctx=IMATRIX_CTX, chunks=IMATRIX_CHUNKS, gpu_layers=999,
            used=None):
    """Importance matrix from the first `chunks` windows of `ctx` tokens. A shorter text gives fewer: the dict
    `used` receives the number llama-imatrix reports."""
    start = time.perf_counter()
    log = _run([Path(bin_dir) / "llama-imatrix", "-m", base_gguf, "-f", text_file, "-o", out_file,
                "-c", ctx, "--chunks", chunks, "-ngl", gpu_layers])
    reported = re.search(r"computing over (\d+) chunks", log)
    if used is not None and reported:
        used["chunks"] = int(reported.group(1))
    return round(time.perf_counter() - start, 1)


def quantize(bin_dir, base_gguf, out_file, qtype, imatrix_file=None, extra=()):
    start = time.perf_counter()
    argv = [Path(bin_dir) / "llama-quantize", *extra]
    if imatrix_file:
        argv += ["--imatrix", imatrix_file]
    _run(argv + [base_gguf, out_file, qtype])
    return round(time.perf_counter() - start, 1)


_KLD = {
    "ppl_quant": r"Mean PPL\(Q\)\s*:\s*([0-9.]+)",
    "ppl_base": r"Mean PPL\(base\)\s*:\s*([0-9.]+)",
    "kl_mean": r"Mean\s+KLD:\s*([0-9.eE+-]+)",
    "kl_p99": r"99\.0%\s+KLD:\s*([0-9.eE+-]+)",
    "kl_p999": r"99\.9%\s+KLD:\s*([0-9.eE+-]+)",
    "kl_median": r"Median\s+KLD:\s*([0-9.eE+-]+)",
    "kl_max": r"Maximum KLD:\s*([0-9.eE+-]+)",
    "top1_agreement_pct": r"Same top p:\s*([0-9.]+)",
}


def parse_kld(text):
    """The summary block that llama-perplexity --kl-divergence prints."""
    found = {}
    for key, pattern in _KLD.items():
        m = re.search(pattern, text)
        if m:
            found[key] = float(m.group(1))
    missing = {"kl_mean", "top1_agreement_pct"} - found.keys()
    if missing:
        raise ValueError(f"llama-perplexity output lacks {sorted(missing)}")
    return found


def gate(bin_dir, base_gguf, quant_gguf, text_file, work, *, ctx=512, chunks=64, gpu_layers=999, reuse_base=False):
    """KL(BF16‖quantized), top-1 agreement and perplexity on held-out text, inside llama.cpp.

    The BF16 logits go to work/base.kld. `reuse_base` takes them from the previous call instead, which must have
    had the same base, text, ctx and chunks."""
    base_logits = Path(work) / "base.kld"
    if not reuse_base:
        _run([Path(bin_dir) / "llama-perplexity", "-m", base_gguf, "-f", text_file, "-c", ctx, "--chunks", chunks,
              "-ngl", gpu_layers, "--kl-divergence-base", base_logits])
    out = _run([Path(bin_dir) / "llama-perplexity", "-m", quant_gguf, "-c", ctx, "--chunks", chunks,
                "-ngl", gpu_layers, "--kl-divergence-base", base_logits, "--kl-divergence"])
    result = parse_kld(out)
    # llama-simple prints the generated text on stdout and its logs on stderr.
    proc = subprocess.run([str(Path(bin_dir) / "llama-simple"), "-m", str(quant_gguf), "-n", "24",
                           "-ngl", str(gpu_layers), "The capital of France is"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-simple failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    result["sample"] = proc.stdout.strip()[-300:]
    result["note"] = ("llama-perplexity segments the held-out text itself and scores the second half of each "
                      "window, so these perplexities compare only with this file's BF16 base, not with vLLM's")
    return result
