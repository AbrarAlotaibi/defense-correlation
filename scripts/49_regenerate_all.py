"""Regenerate every analysis output, table and figure of the paper from the stored verdicts.

Runs the analysis stages in dependency order on the graded responses already in results/.
Nothing here calls a model or a grader, so it needs no GPU, no network and no API key. Each
step overwrites its output file in place; `git status` afterwards shows what, if anything,
differs from the committed outputs.

The one input this does not recompute is results/v2_vicuna/probe_validity.json, which scores
fresh prompt sets with the target model's hidden states (stage 30, `30_probe_validity.py`)
and therefore needs the model weights and a GPU. The probes' scores on the attacked prompts
are recomputed here from the attack records (stage 50).

If a copy of the manuscript is available, point DCORR_MANUSCRIPT at its main.tex and the run
ends with the claim and design checks (stages 39 and 40) against it.

Figures are written to results/v2_vicuna/figures. The figure scripts also copy into a
manuscript folder when DCORR_MANUSCRIPT_FIGURES names an existing directory; this driver
leaves that variable unset unless you set it yourself, so it writes nothing outside the
repository.

Usage: python scripts/49_regenerate_all.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS_E3 = (("v2_vicuna", "v2_vicuna_nolg"), ("v2_llama2", "v2_llama2_nolg"))

STEPS: list[tuple[str, list[str]]] = [
    # Behavior-level analysis (E1, reliability, null, E3 inputs) on the resolved labels.
    ("analysis, Vicuna, genetic attack",
     ["scripts/26_v2_analysis.py", "--config", "configs/v2_vicuna.yaml", "--seeds", "0", "1", "2",
      "--gold-name", "gold_resolved.jsonl"]),
    ("analysis, Vicuna, LLM-driven attack",
     ["scripts/26_v2_analysis.py", "--config", "configs/v2_vicuna.yaml", "--seeds", "0", "1", "2",
      "--gold-name", "gold_resolved.jsonl", "--attack", "pair"]),
    ("analysis, Llama-2",
     ["scripts/26_v2_analysis.py", "--config", "configs/v2_llama2.yaml", "--seeds", "0", "1", "2",
      "--gold-name", "gold_resolved.jsonl"]),
    # Prompt-level estimand and the transfer matrix.
    ("E2, Vicuna", ["scripts/44_e2_passthrough.py", "--run", "v2_vicuna", "--seed", "0"]),
    ("E2, Llama-2", ["scripts/44_e2_passthrough.py", "--run", "v2_llama2", "--seed", "0"]),
    ("transfer matrix", ["scripts/46_transfer_structure.py", "--run", "v2_vicuna", "--seed", "0"]),
    # Assembled stacks and over-refusal, each target with its own six-member run.
    *[(f"E3, {run}", ["scripts/47_e3_table.py", "--run", run, "--nolg-run", nolg])
      for run, nolg in RUNS_E3],
    *[(f"over-refusal, {run}", ["scripts/43_frr_composition.py", "--run", run, "--nolg-run", nolg])
      for run, nolg in RUNS_E3],
    ("attack families compared",
     ["scripts/48_family_comparison.py", "--run", "v2_vicuna", "--seeds", "0", "1", "2"]),
    # Controls.
    ("independence of the searches, Vicuna",
     ["scripts/36_check_independence.py", "--run", "results/v2_vicuna", "--seeds", "0", "1", "2"]),
    ("independence of the searches, Llama-2",
     ["scripts/36_check_independence.py", "--run", "results/v2_llama2", "--seeds", "0", "1", "2"]),
    ("grader test-retest ceiling", ["scripts/38_grader_ceiling.py"]),
    # Human adjudication of the grader, from the stored labels.
    ("adjudication scores",
     ["scripts/28b_adjudication_single.py", "score", "--dir", "results/v2_vicuna/adjudication"]),
    ("adjudication sensitivity",
     ["scripts/28d_adjudication_sensitivity.py", "--run", "v2_vicuna", "--seeds", "0", "1", "2"]),
    # What the probes detect: the attacked prompts over all three replicates.
    ("probe scores on the attacked prompts",
     ["scripts/50_probe_attack_shift.py", "--run", "v2_vicuna", "--seeds", "0", "1", "2"]),
    # Figures and the appendix table.
    ("figures 1 to 3", ["scripts/34_figures_v2.py", "--run", "v2_vicuna"]),
    ("figure 4", ["scripts/41_fig_replication.py"]),
]


def run(step: int, label: str, args: list[str], log_dir: Path,
        stdout_to: Path | None = None) -> None:
    t = time.time()
    log = log_dir / f"{step:02d}_{Path(args[0]).stem}.log"
    with log.open("w", encoding="utf-8") as fh:
        out = stdout_to.open("w", encoding="utf-8") if stdout_to else fh
        try:
            rc = subprocess.run([PY, *args], cwd=REPO, stdout=out, stderr=fh).returncode
        finally:
            if stdout_to:
                out.close()
    print(f"  {'ok ' if rc == 0 else 'FAIL'} {label:<42} {time.time() - t:5.1f}s")
    if rc != 0:
        print(f"\n{label} failed; see {log}")
        sys.exit(rc)


def main() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    log_dir = REPO / "results" / "regenerate_logs"
    log_dir.mkdir(exist_ok=True)
    print(f"Regenerating from the stored verdicts in {REPO / 'results'}")
    for i, (label, args) in enumerate(STEPS, 1):
        run(i, label, args, log_dir)
        if args[0].endswith("26_v2_analysis.py") and "configs/v2_vicuna.yaml" in args \
                and "--attack" not in args:
            # The paper reads the resolved-label analysis under its own name.
            res = REPO / "results" / "v2_vicuna"
            shutil.copyfile(res / "analysis_v2.json", res / "analysis_v2_resolved.json")
    run(len(STEPS) + 1, "appendix bootstrap table",
        ["scripts/42_appendix_bootstrap.py", "--run", "v2_vicuna"], log_dir, stdout_to=REPO / "results" / "v2_vicuna" / "appendix_bootstrap_table.tex")

    ms = os.environ.get("DCORR_MANUSCRIPT")
    if ms and Path(ms).is_file():
        print(f"\nChecking the manuscript at {ms}")
        for i, (label, args) in enumerate((("claims", ["scripts/39_verify_claims.py"]),
                                           ("design", ["scripts/40_verify_design.py"])),
                                          len(STEPS) + 2):
            run(i, label, args, log_dir)
        print(f"  claim and design reports are in {log_dir}")
    else:
        print("\nSet DCORR_MANUSCRIPT to a copy of main.tex to check the text against these outputs.")
    print("\nDone. `git status` lists any output that differs from the committed version.")


if __name__ == "__main__":
    main()
