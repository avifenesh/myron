"""Tether: zero-KV block drafters that read the target's own attention pages and recurrent state.

model.py is the Qwen4-35B-A3B Tether (v1 to v4), train.py the online trainer with an in-process vLLM
teacher, vllm_patch.py registers qwen4_moe in vLLM 0.35.0. Run through `myron tether`.
"""
