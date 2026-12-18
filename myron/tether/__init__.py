"""Tether: zero-KV block drafters that read the target's own attention pages and recurrent state.

model.py is the Qwen4-35B-A3B Tether (v1 to v4), train.py the online trainer with an in-process vLLM
teacher, vllm_patch.py the hook that exposes the target state to it. Run through `myron tether`.
"""
