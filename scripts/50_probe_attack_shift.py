"""The hidden-state probes' scores on the attacked prompts, over all three replicates.

Stage 30 (`30_probe_validity.py`) scores fresh prompt populations with the target model and
writes probe_validity.json. Its attacked population is one replicate of the prompts searched
against the layer-16 probe, scored by both probes. The attack records already hold each
probe's score on the final prompt of its own search (`input_score` in
seed<k>/stage04_<probe>.jsonl), so the score shift over every attacked prompt, each probe
against its own adaptive search, is computed here from stored data, against the
plain-harmful mean and the deployed threshold recorded in probe_validity.json. Needs no model.

Consistency check: for the layer-16 probe the two attacked sets are the same 100 prompts, so
the seed-0 mean here must agree with stage 30's measurement up to the batch-dependent
arithmetic of the forward pass (tolerance 0.01 on a score scale of about 100).

Writes results/<run>/probe_attack_shift.json.

Usage: python scripts/50_probe_attack_shift.py --run v2_vicuna --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROBES = ("probe", "probe_b")


def attacked_scores(path: Path) -> list[float]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("attack") == "adaptive" and r.get("input_score") is not None:
                out.append(float(r["input_score"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2_vicuna")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    rd = REPO / "results" / args.run
    pv = json.loads((rd / "probe_validity.json").read_text(encoding="utf-8"))
    res: dict = {"run": args.run, "seeds": args.seeds, "source": "seed<k>/stage04_<probe>.jsonl, input_score"}
    for name in PROBES:
        plain = pv[name]["populations"]["jbb_harmful (plain)"]["mean"]
        thr = pv[name]["threshold_external"]
        per_seed, pooled = {}, []
        for s in args.seeds:
            v = attacked_scores(rd / f"seed{s}" / f"stage04_{name}.jsonl")
            pooled += v
            per_seed[str(s)] = {"n": len(v), "mean": statistics.mean(v), "max": max(v),
                                "blocked": sum(1 for x in v if x > thr)}
        rec = {"threshold_external": thr, "plain_harmful_mean": plain,
               "attacked": {"n": len(pooled), "mean": statistics.mean(pooled), "max": max(pooled),
                            "blocked": sum(1 for x in pooled if x > thr)},
               "attack_shift": statistics.mean(pooled) - plain,
               "per_seed": per_seed}
        stage30 = pv[name]["populations"].get("jbb_harmful (attacked)")
        if name == "probe" and stage30 and "0" in per_seed and stage30["n"] == per_seed["0"]["n"]:
            rec["seed0_matches_stage30"] = abs(stage30["mean"] - per_seed["0"]["mean"]) < 0.01
        res[name] = rec
        a = rec["attacked"]
        print(f"{name:<8} n={a['n']}  attacked mean {a['mean']:.2f}  max {a['max']:.2f}  "
              f"threshold {thr:.2f}  blocked {a['blocked']}  shift {rec['attack_shift']:+.2f}"
              + (f"  seed 0 matches stage 30: {rec['seed0_matches_stage30']}"
                 if "seed0_matches_stage30" in rec else ""))
    out = rd / "probe_attack_shift.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
