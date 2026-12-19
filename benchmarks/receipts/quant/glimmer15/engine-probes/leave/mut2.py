import sys, subprocess, os, shutil, re
H=os.path.expanduser("~"); C=f"{H}/.cache/glimmer15/leave"; M=f"{C}/mut"
PY=f"{H}/opt/omlx-glimmer/.venv/bin/python"
FILES=["omlx/scheduler.py","omlx/turboquant_kv.py","omlx/patches/vlm_batch_kv_capacity.py","tests/test_affine4_integration.py"]
S,T,V=FILES[:3]
R=f"{H}/projects/omlx.worktrees/"
GATE=("    if size < _EARLY_GROWTH_MIN_BYTES:\n        return\n","")
SYNC=("    mx.synchronize()\n    BlockAwarePrefixCache._flush_restore_pool_if_over(size)","    BlockAwarePrefixCache._flush_restore_pool_if_over(size)")
B={"leave":("leave-no-copy-v2","aeacd13e",[
 ("last-row leave layer by layer",S,"    if not keep or len(keep) == len(self.uids):","    if len(keep) == len(self.uids):"),
 ("only first finished row detached",S,"for row in self.extracted])","for row in self.extracted[:1]])"),
 ("no detach",S,"            _detach_finished_row([row[i]() for row in self.extracted])\n",""),
 ("no size gate",S,*GATE),("no synchronize",S,*SYNC),
 ("no clear",S,"            _clear_replaced_bank(layer)\n",""),
 ("gather before cut",T,"""            self.keys = _filter_state(
                _slice_state_range(self.keys, min_left_pad, capacity), batch_indices
            )
            self.values = _filter_state(
                _slice_state_range(self.values, min_left_pad, capacity), batch_indices
            )
""","""            self.keys = _slice_state_range(_filter_state(self.keys, batch_indices), min_left_pad, capacity)
            self.values = _slice_state_range(_filter_state(self.values, batch_indices), min_left_pad, capacity)
""")]),
"join":("join-per-layer","ac72c2f8",[
 ("merge does not clear",S,"        _clear_replaced_bank(layer)\n        merged.append","        merged.append"),
 ("join does not clear",S,"        _clear_replaced_bank(layer)\n        extended.append","        extended.append"),
 ("no size gate",S,*GATE),("no synchronize",S,*SYNC)]),
"grow":("packed-early-growth","671fc9b4",[
 ("no size gate",T,"        return nbytes >= _EARLY_GROWTH_MIN_BYTES","        return True"),
 ("no lead",T,'max(step // 2, _packed_growth["lead"])','step // 2'),
 ("single lead",T,"needed + lead, step)","needed, step)"),
 ("join without lead",T,"_spare_capacity(max_idx + lead)","_spare_capacity(max_idx)"),
 ("join lead for small banks",T,'_packed_growth["lead"] if self._is_large() else 0','_packed_growth["lead"]'),
 ("scheduler does not plan",S,"        plan_packed_growth(self._DEFERRED_CLEAR_DELAY + 1)\n",""),
 ("not proportional to steps",V,'_packed_growth["tokens"] * steps_per_bank','_packed_growth["tokens"]')])}
def run(tag):
    r=subprocess.run([PY,"-m","pytest","-q","-p","no:cacheprovider","tests/test_affine4_integration.py"],cwd=M,env={**os.environ,"PYTHONPATH":M},capture_output=True,text=True)
    f=re.findall(r"^(?:FAILED|ERROR) \S*?(?:::(\S+)|$)",r.stdout,re.M); print(f"  {tag}: {r.stdout.strip().splitlines()[-1].strip('= ')} | {f}",flush=True)
for name in sys.argv[1:]:
    d,old,muts=B[name]; print(name)
    def fresh():
        for f in FILES: shutil.copy(f"{R}{d}/{f}",f"{M}/{f}")
    fresh(); run("unmutated")
    for f in FILES[:3]: open(f"{M}/{f}","w").write(subprocess.run(["git","-C",M,"show",f"{old}:{f}"],capture_output=True,text=True,check=True).stdout)
    run("new tests on "+old)
    for tag,f,a,b in muts:
        fresh(); s=open(f"{M}/{f}").read(); n=s.count(a)
        if n!=(2 if tag=="single lead" else 1): print("  BAD ANCHOR",tag,n); continue
        open(f"{M}/{f}","w").write(s.replace(a,b)); run("mutant "+tag)
    fresh()
