"""Score every writer's tips on the held-out test cards: rules, reasons, personal fit, variety and speed.

Reads results/tips_*.json (written by eval_tips.py) and prints one row per writer; writes results/scores.json.
  app ok      tips the app would show (server.tip_ok), out of all decisions on the 64 cards
  strict      cards whose whole tip set passes tip_rules.check (format, length, no contradiction)
  reasons ok  shown tips with no number words and no reason taken from the wrong result
  personal    shown tips that refer to the student's own result for that decision (a keyword heuristic)
  distinct-2  share of distinct word pairs across all shown tips (higher = more varied wording)
  top idea    for each decision, the share of its tips that repeat the most common three-word phrase,
              averaged over decisions (lower = less copy-paste across students)
  top action  the same, on the action only: the part before a reason clause ("since", "because", "as", "so")
              is the advice itself, so a fixed way of stating the reason does not count as repeated advice
  distinct actions  share of distinct actions (first five words of the action) per decision, averaged
  no number words   shown tips with no number written as a word ("one", "first", "single"...), which both blind
              judges count against a tip under the app's no-numbers rule
EVAL_CARDS=ready_eval_cards_v5.json scores the larger test set (each writer on the cards it answered).
Usage: python score_tips.py /path/to/brainprofile
"""
import sys, os, json, re, statistics
from pathlib import Path
from collections import Counter, defaultdict

APP = sys.argv[1]
HERE = Path(__file__).parent
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402
from tip_rules import reason_problems, is_personal, number_words, where_claim_problems  # noqa: E402

cards = {c["id"]: c for c in json.load(open(HERE / os.environ.get("EVAL_CARDS", "ready_eval_cards_v4.json")))}
REASON_SPLIT = re.compile(r"\b(?:since|because|as|so)\b|,\s*(?:given|now that)\b")


def action(tip):
    """The advice without its reason: "Since X, do Y" -> "do Y"; "Do Y because X" -> "Do Y"."""
    t = tip.lower().strip()
    m = re.match(r"(?:since|because|as|given that|now that)\b[^,]*,\s*(.*)", t)
    return m.group(1) if m else REASON_SPLIT.split(t)[0]


def top_share(groups):
    out = []
    for sets in groups.values():
        c = Counter(g for s in sets for g in s)
        if len(sets) >= 3 and c:
            out.append(c.most_common(1)[0][1] / len(sets))
    return out


rows = {}
for f in sorted((HERE / "results").glob("tips_*.json")):
    d = json.load(open(f))
    d["cards"] = [r for r in d["cards"] if r["id"] in cards]  # a writer's file may cover the larger test set too
    if len(d["cards"]) < len(cards):
        continue  # only writers that answered every card of this set are compared
    shown, n_dec, strict, secs = [], 0, 0, []
    for r in d["cards"]:
        c = cards[r["id"]]
        n_dec += len(c["keys"]); strict += not r["strict_problems"]; secs.append(r["seconds"])
        for k in c["keys"]:
            if r["app_ok"].get(k):
                shown.append((k, c["decisions"][k], r["tips"][k], c["card"]))
    words = [re.findall(r"[a-z']+", t.lower()) for _, _, t, _ in shown]
    pairs = [tuple(w[i:i + 2]) for w in words for i in range(len(w) - 1)]
    by_dec, by_dec_act, heads = defaultdict(list), defaultdict(list), defaultdict(list)
    for (k, dec, t, _), w in zip(shown, words):
        by_dec[dec].append({" ".join(w[i:i + 3]) for i in range(len(w) - 2)})
        a = re.findall(r"[a-z']+", action(t))
        by_dec_act[dec].append({" ".join(a[i:i + 3]) for i in range(len(a) - 2)})
        heads[dec].append(" ".join(a[:5]))
    top, top_act = top_share(by_dec), top_share(by_dec_act)
    distinct = [len(set(h)) / len(h) for h in heads.values() if len(h) >= 3]
    bad = sum(bool(reason_problems({k: t}, {k: dec}) or where_claim_problems({k: t}, card)) for k, dec, t, card in shown)
    rows[d["name"]] = {
        "app_ok": f"{len(shown)}/{n_dec}", "strict": f"{strict}/{len(d['cards'])}",
        "reasons_ok": round(1 - bad / max(1, len(shown)), 3),
        "no_number_words": round(sum(not number_words(t) for _, _, t, _ in shown) / max(1, len(shown)), 3),
        "personal": round(sum(is_personal(k, t) for k, _, t, _ in shown) / max(1, len(shown)), 3),
        "distinct_2": round(len(set(pairs)) / max(1, len(pairs)), 3),
        "top_idea": round(statistics.mean(top), 3) if top else None,
        "top_action": round(statistics.mean(top_act), 3) if top_act else None,
        "distinct_actions": round(statistics.mean(distinct), 3) if distinct else None,
        "median_s": round(statistics.median(secs), 1),
    }
json.dump(rows, open(HERE / "results" / ("scores_v5.json" if "v5" in os.environ.get("EVAL_CARDS", "") else "scores.json"), "w"), indent=1)
cols = ["app_ok", "strict", "no_number_words", "reasons_ok", "personal", "top_idea", "top_action", "distinct_actions", "median_s"]
print(f"{'writer':34s}" + "".join(f"{c:>12s}" for c in cols))
for name, r in rows.items():
    print(f"{name:34s}" + "".join(f"{str(r[c]):>12s}" for c in cols))
