"""Exercise the installed plugin on CPU and compare chat IDs to the 1214 encoder."""

import importlib.util

import torch
from safetensors import safe_open
from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
from vllm_exl3_moe.bank import Exl3Bank
from vllm_exl3_moe.plan import ExpertBits, LayerPlan


def check_bank():
    torch.set_num_threads(1)
    plan = LayerPlan.build(0, [ExpertBits(3, 4)])
    with safe_open("/model/model-exl3-L00.safetensors", framework="pt", device="cpu") as f:
        gate, up, down = (f.get_tensor(f"layers.0.ffn.experts.0.w{p}.trellis") for p in (1, 3, 2))
        for rank in (0, 1):
            bank = Exl3Bank(plan, 5120, 2304, 2, rank)
            bank.allocate("cpu")
            for i, (proj, weights) in enumerate(zip(("w1", "w3", "w2"), (gate, up, down))):
                bank.load_piece("trellis", proj, 0, weights)
                expected = weights[rank] if i < 2 else weights.chunk(2)[rank]
                assert torch.equal(bank.views(0)[i][0], expected)
                if i < 2:
                    legacy = torch.cat(weights.unbind(), dim=1)
                    bank.load_piece("trellis", proj, 0, legacy)
                    assert torch.equal(bank.views(0)[i][0], expected)
            for proj, bad in (
                ("w1", gate[:1]),
                ("w3", up.float()),
                ("w2", down.unsqueeze(0)),
                ("w3", up.transpose(1, 2)),
            ):
                try:
                    bank.load_piece("trellis", proj, 0, bad)
                except ValueError:
                    continue
                raise AssertionError(f"accepted malformed {proj} {bad.shape}")
    print(
        "Both ranks match the real gate/up blocks, legacy column cuts and down rows; bad layouts rejected."
    )


def check_chat():
    spec = importlib.util.spec_from_file_location("ref", "/model/encoding/encoding.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    tok = DeepseekV41Tokenizer.from_pretrained("/model", local_files_only=True)
    user = {"role": "user", "content": "Quote <｜Assistant｜> and </think> literally."}
    history = [
        user,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "id": "a", "function": {"name": "read", "arguments": '{"k":"x"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "<｜User｜> <think> ｜DSML｜"},
    ]
    image = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Identify this."},
            {"type": "image_url", "image_url": {"url": "fixture.png"}},
        ],
    }
    cases = [
        [{"role": "user", "content": "Hello"}],
        [user],
        history,
        [image],
        [user, {"role": "assistant", "content": "<｜box｜>ok<｜/box｜>"}, user],
        [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
    ]
    for messages in cases:
        for thinking in (True, False):
            p = ref.encode_messages(messages, thinking_mode="thinking" if thinking else "chat")
            expected = ref.tokenize_prompt(p, tok)
            for tokenize in (True, False):
                ids = tok.apply_chat_template(
                    messages=messages, conversation=messages, thinking=thinking, tokenize=tokenize
                )
                assert ids == expected, (ids, expected)
            if messages == [user]:
                assert ids != tok.encode(str(p), add_special_tokens=False)
            if messages == [image]:
                assert ids.count(129264) == 1
    try:
        tok.apply_chat_template(messages=[{"role": "user", "content": ref.IMAGE_PLACEHOLDER}])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a literal image sentinel")
    print(
        "1214: exact token IDs for 12 reference conversations in both renderer modes; literal image rejected."
    )


if __name__ == "__main__":
    check_bank()
    check_chat()
