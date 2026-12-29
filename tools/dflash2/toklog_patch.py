import os, vllm
p = os.path.join(os.path.dirname(vllm.__file__), 'v1/engine/async_llm.py')
s = open(p).read()
old = """                finished = out.finished
                if out is not STREAM_FINISHED:
                    yield out
"""
new = """                finished = out.finished
                if out is not STREAM_FINISHED and os.environ.get("VLLM_TOKLOG"):
                    _acc = _TOKLOG.setdefault(out.request_id, [None, []])
                    if _acc[0] is None and out.prompt_token_ids:
                        _acc[0] = list(out.prompt_token_ids)
                    if out.outputs:
                        _acc[1].extend(out.outputs[0].token_ids)
                    if finished:
                        import json as _json
                        _TOKLOG.pop(out.request_id, None)
                        with open(os.environ["VLLM_TOKLOG"], "a") as _f:
                            _f.write(_json.dumps({"p": _acc[0], "o": _acc[1], "s": session_id,
                                                  "f": out.outputs[0].finish_reason if out.outputs else None}) + "\\n")
                if out is not STREAM_FINISHED:
                    yield out
"""
if '_TOKLOG' not in s:
    assert old in s and 'session_id: str | None' in s, 'this vLLM is not the one the patch was written for (0.35)'
    s = s.replace(old, new, 1)
    s = s.replace('\nclass AsyncLLM', '\n_TOKLOG: dict = {}\n\n\nclass AsyncLLM', 1)
    if '\nimport os\n' not in s:
        s = 'import os\n' + s
    open(p, 'w').write(s)
    print('patched')
elif new in s:
    print('already')
else:
    raise SystemExit('an older token log patch is in place; reinstall vLLM, then patch again')
