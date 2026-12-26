"""Apply the pre-registered decision rule (PREREG.md, tulu-3 contingency) to the run results. No judgement here.

Usage: judge.py RUNS_DIR   (holds lora-s{0,1,2}/, principal-s{0,1,2}/, random-s{0,1,2}/ each with result.json)
"""

import json
import statistics
import sys
from pathlib import Path

ARMS = ("lora", "principal", "random")
SEEDS = (0, 1, 2)


def main() -> None:
    root = Path(sys.argv[1])
    r = {(a, s): json.loads((root / f"{a}-s{s}" / "result.json").read_text()) for a in ARMS for s in SEEDS}
    wiki = {k: v["d_wiki"] for k, v in r.items()}
    c4 = {k: v["d_c4"] for k, v in r.items()}
    nll = {k: v["heldout_nll"] for k, v in r.items()}

    def mean(d, arm):
        return statistics.fmean(d[(arm, s)] for s in SEEDS)

    c1_ratio = mean(wiki, "principal") <= 0.5 * mean(wiki, "lora")
    c1_pairs = all(wiki[("principal", s)] < wiki[("lora", s)] for s in SEEDS)
    c2 = mean(nll, "principal") <= mean(nll, "lora") + 0.02
    c3 = mean(wiki, "random") >= 0.8 * mean(wiki, "lora")
    out = {
        "per_seed": {f"{a}-s{s}": {"d_wiki": wiki[(a, s)], "d_c4": c4[(a, s)], "heldout_nll": nll[(a, s)]}
                     for a in ARMS for s in SEEDS},
        "mean": {a: {"d_wiki": mean(wiki, a), "d_c4": mean(c4, a), "heldout_nll": mean(nll, a)} for a in ARMS},
        "base_heldout_nll": r[("lora", 0)].get("base_heldout_nll"),
        "criteria": {
            "1_ratio_principal_le_half_lora": c1_ratio,
            "1_lower_in_every_seed_pair": c1_pairs,
            "2_heldout_nll_principal_le_lora_plus_0.02": c2,
            "3_random_ge_0.8_lora": c3,
        },
    }
    if c1_ratio and c1_pairs and c2 and c3:
        out["verdict"] = "positive: ship principal as a Myron option, default off"
    elif c1_ratio and c1_pairs and c3:
        out["verdict"] = "criterion 2 failed with 1 and 3 holding: run the e=0.80 follow-up arm (three seeds), judge by the same rule"
    else:
        out["verdict"] = "negative: JOURNAL entry with the numbers, delete the code"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
