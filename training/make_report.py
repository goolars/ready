"""Build results/REPORT.md from the saved results, so every number in the write-up comes from a file.

Reads results/scores.json (score_tips.py) and results/judge_*.json (judge_pairs.py).
Usage: python make_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
NAMES = {
    "ready-qwen-v7-q8": "Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec)",
    "ready-qwen-v6-q8": "Ready v6 · Qwen3.5-4B fine-tuned (best of n, no reasons)",
    "ready-qwen-v5-q8": "Ready v5 · Qwen3.5-4B fine-tuned (best of n, judged)",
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
HEAD = ["| Writer | Tips shown | All strict rules | No number words | Reasons correct | Cites own result | Same advice reused | Median time |",
        "|---|---|---|---|---|---|---|---|"]


def table(scores):
    out = []
    for key, name in NAMES.items():
        s = scores.get(key)
        if s:
            nw = f"{s['no_number_words']:.0%}" if "no_number_words" in s else "–"
            out.append(f"| {name} | {s['app_ok']} | {s['strict']} | {nw} | {s['reasons_ok']:.0%} | {s['personal']:.0%} | "
                       f"{s['top_action']:.0%} | {s['median_s']} s |")
    return out


lines = ["# Results on the 64 held-out test cards", ""] + HEAD + table(scores)
if (R / "scores_v5.json").exists():
    lines += ["", "## The larger test set: 256 cards", "",
              "The same 32 held-out people, 192 more cards built under the app's current WHERE rule (most people get "
              "*Study in silence*, including some whose recall was not lower with sound).", ""] + HEAD + table(
        json.loads((R / "scores_v5.json").read_text()))
lines += ["", "## Blind pairwise judging", "",
          "Each card judged twice with the sets in swapped order; a writer wins a card only if it wins in both orders.", "",
          "| Judge | A | B | A wins | Ties | B wins | A's win rate |", "|---|---|---|---|---|---|---|"]
for f in sorted(R.glob("judge_*.json"), key=lambda f: ("_256" in f.name, f.name)):
    s = json.loads(f.read_text())["summary"]
    lines.append(f"| {s['judge']}{' · 256 cards' if '_256' in f.name else ''} | {NAMES.get(s['a'], s['a'])} | {NAMES.get(s['b'], s['b'])} | {s['a_wins']} | {s['ties']} | "
                 f"{s['b_wins']} | {(s['a_wins'] + s['ties'] / 2) / (s['a_wins'] + s['ties'] + s['b_wins']):.0%} |")
(R / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
