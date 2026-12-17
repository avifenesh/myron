"""Frozen inputs for the two-model transfer check. No model downloads at runtime."""

SOURCES = {
    "smol": {
        "repo": "HuggingFaceTB/SmolLM2-360M",
        "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        "source": {
            "config.json": "34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a",
            "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            "model.safetensors": "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f",
        },
        "layout": [32, 960, 2560, 361_821_120, 361_758_720],
        "module": "llama",
        "model_sha256": "dfb656511e6740781cd0563f7994a78b3404c199b9aebaa2fbca28a19e280891",
    },
    "qwen2": {
        "repo": "Qwen/Qwen2.5-0.5B",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "source": {
            "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        },
        "layout": [24, 896, 4864, 494_032_768, 493_961_216],
        "module": "qwen2",
        "model_sha256": "937e0321ef06a34efbd66d2ce0ce1e715aab98da4acefa376c8cd29291a0bc83",
    },
}

VARIANTS = ("conditional", "anchor", "concentrated")
ARMS = ("dense", "stock64", "oqfit", "refit", *VARIANTS)
SCRIPTS = ("bench_w8_transfer.py", "w8_transfer_sources.py", "bench_mlx_affine.py", "ablate_mlx_affine.py",
           "bench_w8_refit.py", "bench_w8_swiglu.py")


def payload(pin):
    *_, total, packed = pin["layout"]
    return packed + 4 * (packed // 64) + 2 * (total - packed)
