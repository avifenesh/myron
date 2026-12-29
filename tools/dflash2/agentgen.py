"""Run headless Claude Code sessions against Qwen4 (vLLM, provider sampling) on coding tasks.
Every model call is logged by vLLM (VLLM_TOKLOG) as exact prompt/output token ids."""
import json, os, random, subprocess, sys, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.home() / 'agent'
REPOS = ROOT / 'repos'
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64

SRC_EXT = {'.py', '.go', '.ts', '.js', '.rs', '.c', '.h', '.java', '.rb', '.sh'}
TASKS = [
    "Read {f} and write unit tests for its main public functions. Put them where this repo keeps tests and run them.",
    "Look for bugs or unhandled edge cases in {f}. Fix the real ones and explain each fix briefly.",
    "Explain how {f} fits into this project: what calls it, what it depends on, and the main data flow.",
    "Refactor the longest function in {f} into smaller pieces without changing behavior. Run any existing tests afterwards.",
    "Add clear docstrings or doc comments to the public API in {f}.",
    "Review {f} as a code reviewer: list concrete issues with line references, ordered by severity.",
    "Add input validation with helpful error messages to the public entry points in {f}, and a test for each new error.",
    "Find where errors are handled in {f} and make them consistent. Show the diff summary when done.",
    "Write a short design note in NOTES.md describing the architecture of this repository, based on reading the code.",
    "Implement a small but useful improvement to {f} (for example caching, better logging, or a missing option). Keep it minimal and test it.",
    "Search the codebase for TODO or FIXME comments, pick one that is feasible, and implement it.",
    "Add type annotations to {f} where they are missing and make sure the module still imports or compiles.",
]

def pick_file(repo: Path):
    files = [p for p in repo.rglob('*') if p.is_file() and p.suffix in SRC_EXT and '.git' not in p.parts
             and 'test' not in p.name.lower() and 2000 < p.stat().st_size < 60000]
    return rng.choice(files).relative_to(repo) if files else None

def session(i, repo_name, task):
    work = ROOT / 'work' / f's{i:04d}'
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(REPOS / repo_name, work, symlinks=True)
    env = {**os.environ, 'ANTHROPIC_BASE_URL': 'http://127.0.0.1:8100', 'ANTHROPIC_AUTH_TOKEN': 'local',
           'ANTHROPIC_MODEL': 'qwen4', 'ANTHROPIC_SMALL_FAST_MODEL': 'qwen4', 'ANTHROPIC_DEFAULT_HAIKU_MODEL': 'qwen4',
           'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1', 'DISABLE_TELEMETRY': '1', 'DISABLE_AUTOUPDATER': '1',
           'CLAUDE_CONFIG_DIR': str(ROOT / 'cfg' / f's{i:04d}'),
           # vLLM hands this header to the token log, so the trainer can hold out whole sessions.
           'ANTHROPIC_CUSTOM_HEADERS': f'X-Session-ID: s{i:04d}'}
    t0 = time.time()
    try:
        r = subprocess.run(['claude', '-p', task, '--model', 'qwen4', '--max-turns', '40',
                            '--dangerously-skip-permissions', '--output-format', 'json'],
                           cwd=work, env=env, capture_output=True, text=True, timeout=1500)
        rc, out = r.returncode, r.stdout[-400:]
    except subprocess.TimeoutExpired:
        rc, out = 'timeout', ''
    shutil.rmtree(work, ignore_errors=True)
    rec = {'i': i, 'repo': repo_name, 'task': task, 'rc': rc, 's': round(time.time() - t0), 'tail': out}
    with open(ROOT / 'sessions.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps({k: rec[k] for k in ('i', 'repo', 'rc', 's')}), flush=True)

repos = sorted(p.name for p in REPOS.iterdir() if p.is_dir())
jobs = []
for i in range(N):
    repo = rng.choice(repos)
    f = pick_file(REPOS / repo)
    t = rng.choice(TASKS)
    if '{f}' in t and f is None:
        continue
    jobs.append((i, repo, t.format(f=f)))
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
with ThreadPoolExecutor(int(os.environ.get('PAR', '12'))) as ex:
    list(ex.map(lambda j: session(j[0] + start, j[1], j[2]), jobs))
