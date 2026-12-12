"""Build results/REPORT.md from the saved results, so every number in the write-up comes from a file.

Reads results/scores.json (score_tips.py) and results/judge_*.json (judge_pairs.py).
Usage: python make_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
NAMES = {
    "ready-qwen-v4-q8": "Ready v4 · Qwen3.5-4B fine-tuned (literal reasons)",
    "ready-qwen-v3-q8": "Ready v3 · Qwen3.5-4B fine-tuned (free reasons)",
    "ready-qwen-v2-q8": "Ready v2 · Qwen3.5-4B fine-tuned (rules only)",
    "ready-qwen-v1": "Ready v1 · Qwen3.5-4B fine-tuned (first run)",
    "qwen3.5-4b-base-blueprint": "Qwen3.5-4B + rules · not fine-tuned",
    "qwen3.5-4b-base-card": "Qwen3.5-4B, card only · not fine-tuned",
    "gemma-4-31b-it": "Gemma 4 31B + rules · hosted",
    "qwen3.5-397b-blueprint": "Qwen 3.5 397B + rules · hosted",
}
scores = json.loads((R / "scores.json").read_text())
lines = ["# Results on the 64 held-out test cards", "",
         "| Writer | Tips shown | All strict rules | Reasons correct | Cites own result | Same advice reused | Median time |",
         "|---|---|---|---|---|---|---|"]
for key, name in NAMES.items():
    s = scores.get(key)
    if s:
        lines.append(f"| {name} | {s['app_ok']} | {s['strict']} | {s['reasons_ok']:.0%} | {s['personal']:.0%} | "
                     f"{s['top_action']:.0%} | {s['median_s']} s |")
lines += ["", "## Blind pairwise judging", "",
          "Each card judged twice with the sets in swapped order; a writer wins a card only if it wins in both orders.", "",
          "| Judge | A | B | A wins | Ties | B wins | A's win rate |", "|---|---|---|---|---|---|---|"]
for f in sorted(R.glob("judge_*.json")):
    s = json.loads(f.read_text())["summary"]
    lines.append(f"| {s['judge']} | {NAMES.get(s['a'], s['a'])} | {NAMES.get(s['b'], s['b'])} | {s['a_wins']} | {s['ties']} | "
                 f"{s['b_wins']} | {s['a_win_rate']:.0%} |")
(R / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
