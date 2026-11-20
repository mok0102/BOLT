"""Write heldout final simple-regret tables for the synthetic H ablation."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "synthetic_experiment/eval2/results/h0_h1_scaling_comparison.md"


def _value(run: str, arm: str, budget: int) -> str:
    path = RUNS / run / "aggregate/heldout_per_task.csv"
    if not path.exists():
        return "pending"
    frame = pd.read_csv(path)
    values = frame[(frame.arm == arm) & (frame.oracle_calls == budget)].simple_regret
    if values.empty:
        return "pending"
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def main() -> None:
    lines = [
        "# Synthetic ORPT horizon comparison",
        "",
        "Final simple regret across heldout tasks, mean ± sample standard deviation; lower is better.",
        "Quadratic: 10 heldout tasks, 5 initial points + 100 BO calls. "
        "Ackley-53: 20 heldout tasks, 5 initial points + 50 BO calls.",
    ]
    settings = [
        ("Quadratic", "synthetic_quadratic_linear_t_uniform_30train_10heldout_h1_budget100",
         "synthetic_quadratic_linear_t_uniform_30train_10heldout_h0_budget100", [2, 5, 10, 20, 30], 100),
        ("Ackley-53", "synthetic_ackley53_50train_20heldout_additive_v1_h1",
         "synthetic_ackley53_50train_20heldout_additive_v1_h0", [1, 2, 5, 10, 20, 30, 40, 50], 50),
    ]
    for name, h1, h0, milestones, budget in settings:
        lines.extend(["", f"## {name}", "", "| Training tasks | BOLT | ORPT (H=0) | ORPT (H=1) |",
                      "| ---: | ---: | ---: | ---: |"])
        for m in milestones:
            lines.append(f"| {m} | {_value(h1, f'BOLT-{m}', budget)} | "
                         f"{_value(h0, f'ORPT-{m}', budget)} | {_value(h1, f'ORPT-{m}', budget)} |")
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
