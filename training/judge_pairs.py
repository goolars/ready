"""Blind pairwise judging of two tip writers on the held-out test cards.

For each card a judge model on Adaption sees the student's card, the app's writing rules and two unlabeled tip
sets, and picks the better one or a tie. Every card is judged twice with the sets in swapped order; a writer wins
the card only if it wins in both orders, anything else is a tie. This cancels the judges' habit of preferring
whichever answer comes first. Judges come from other model families than the writers being compared.

Usage: python judge_pairs.py /path/to/brainprofile NAME_A NAME_B JUDGE_MODEL
Reads results/tips_NAME_A.json and results/tips_NAME_B.json; writes results/judge_JUDGE_A_vs_B.json.
"""
import sys, json, re, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

APP, NA, NB, JUDGE = sys.argv[1:5]
HERE = Path(__file__).parent
sys.path.insert(0, APP)
import server  # noqa: E402  (loads the API key from the app's .env)
sys.path.insert(0, str(HERE))
from adaption_call import respond  # noqa: E402

cards = {c["id"]: c for c in json.load(open(HERE / os.environ.get("EVAL_CARDS", "ready_eval_cards_v4.json")))}
A = {r["id"]: r for r in json.load(open(HERE / "results" / f"tips_{NA}.json"))["cards"]}
B = {r["id"]: r for r in json.load(open(HERE / "results" / f"tips_{NB}.json"))["cards"]}

RUBRIC = """You are grading tips written for a student's study plan. The plan decisions are fixed; the tips must follow them.
The writer was given these rules:
---
""" + server.BLUEPRINT + """
---
The ideas listed per decision are examples: any concrete, sensible idea that follows the decision is as good.
Compare tip set 1 and tip set 2 for the student below. Judge, in this order: does each tip follow its decision exactly;
is it concrete (a place, tool or routine for this week) rather than vague; does it fit this student, and if it gives a
reason, is that reason true to the result the decision comes from (sound vs silence for where, memory span for chunk size,
switching for mixing, sleep for sleep); does it obey every rule (no digits or spelled-out numbers, no diagnoses, no claims
that the EEG shows ability, plain text). A missing tip is a serious fault.
Reply with one short line of reasoning, then a last line that is exactly one of: WINNER: 1 / WINNER: 2 / WINNER: TIE"""


def shown(r, keys):
    # what a student would see: the model's tip if the app accepts it, otherwise nothing from this writer
    return "\n".join(f"{k}: {r['tips'][k] if r['app_ok'].get(k) else '(missing)'}" for k in keys)


def ask(card, t1, t2):
    msg = f"Student card:\n{card['card']}\n\nTip set 1:\n{t1}\n\nTip set 2:\n{t2}"
    for _ in range(3):
        # waits out Adaption's per-minute rate limit instead of counting a refused request as a tie
        out = respond(JUDGE, msg, instructions=RUBRIC, max_output_tokens=8000, temperature=0, timeout=300, think=True)
        m = re.findall(r"WINNER:\s*(1|2|TIE)", out.upper())
        if m:
            return m[-1], out.strip()
    return "TIE", "(no verdict)"


def judge(cid):
    card = cards[cid]
    ta, tb = shown(A[cid], card["keys"]), shown(B[cid], card["keys"])
    (w1, o1), (w2, o2) = ask(card, ta, tb), ask(card, tb, ta)
    v = "A" if (w1, w2) == ("1", "2") else "B" if (w1, w2) == ("2", "1") else "tie"
    return {"id": cid, "verdict": v, "orders": [w1, w2], "reason_A_first": o1[-400:], "reason_B_first": o2[-400:]}


with ThreadPoolExecutor(4) as pool:  # Adaption queues requests beyond about 4 at a time
    log = list(pool.map(judge, list(cards)))
t = {k: sum(r["verdict"] == k for r in log) for k in ("A", "tie", "B")}
n = len(log)
summary = {"judge": JUDGE, "a": NA, "b": NB, "cards": n, "a_wins": t["A"], "ties": t["tie"], "b_wins": t["B"],
           "a_win_rate": round((t["A"] + 0.5 * t["tie"]) / n, 3),
           "no_verdict": sum("(no verdict)" in (r["reason_A_first"] + r["reason_B_first"]) for r in log)}
json.dump({"summary": summary, "cards": log}, open(HERE / "results" / f"judge_{JUDGE}_{NA}_vs_{NB}{'_256' if 'v5' in os.environ.get('EVAL_CARDS', '') else ''}.json", "w"), indent=1)
print(json.dumps(summary))
