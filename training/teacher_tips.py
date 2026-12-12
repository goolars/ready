"""Teacher answers for the v4 training cards.

A large model on Adaption (Qwen 3.5 397B, thinking off) writes a tip set per card under the app's own writing
rules (server.BLUEPRINT). Each answer goes through tip_rules.check; the first one that passes is kept (up to
three tries), and cards with no clean answer are dropped. The student is trained on the card
alone (no rules in the prompt), so it has to learn the rules from these answers.

Usage: python teacher_tips.py /path/to/brainprofile   (needs ADAPTION_API_KEY, read from the app's .env)
Writes ready_plan_sft_v4.jsonl (id, prompt, completion) and teacher_v4_log.json next to this script.
"""
import sys, json, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

APP = sys.argv[1]
HERE = Path(__file__).parent
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402  (loads the API key from the app's .env)
from tip_rules import check  # noqa: E402
from adaption import Adaption  # noqa: E402

TEACHER = "qwen3.5-397b"
client = Adaption()
random.seed(4)
cards = pd.read_csv(HERE / "ready_plan_cards_v4_train.csv")
if len(sys.argv) > 2:  # pilot on the first N cards
    cards = cards.head(int(sys.argv[2]))


def decisions_of(card):
    import re
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)", card)}


def ask(card, temperature):
    for _ in range(3):
        try:
            return client.responses.create(model=TEACHER, instructions=server.BLUEPRINT, input=card,
                                           max_output_tokens=600, temperature=temperature, timeout=120,
                                           extra_body={"reasoning": {"effort": "none"}}).output_text  # thinking off: on, it spends the whole budget and returns nothing
        except Exception:
            continue
    return ""


def teach(row):
    card = row.prompt
    dec = decisions_of(card); keys = list(dec)
    tried = []
    for temp in (0.7, 0.7, 0.9):  # up to three tries; stop at the first answer that passes every check
        text = ask(card, temp)
        tips, problems = check(text, keys, dec, server.tip_ok, server.parse_tips)
        tried.append({"text": text, "problems": problems})
        if not problems:
            break
    good = [t for t in tried if not t["problems"]]
    pick = random.choice(good) if good else None
    completion = None
    if pick:
        tips = server.parse_tips(pick["text"], set(keys))
        completion = "\n".join(f"{k}: {tips[k]}" for k in keys)
    return {"id": row.id, "prompt": card, "completion": completion, "tried": tried}


with ThreadPoolExecutor(4) as pool:  # Adaption queues requests beyond about 4 at a time
    results = list(pool.map(teach, cards.itertuples()))

kept = [r for r in results if r["completion"]]
with open(HERE / "ready_plan_sft_v4.jsonl", "w") as f:
    for r in kept:
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "completion": r["completion"]}) + "\n")
from collections import Counter
fails = Counter(p.split(":")[-1].strip() if ":" in p else p for r in results for t in r["tried"] for p in t["problems"])
n_cand = sum(len(r["tried"]) for r in results); n_ok = sum(not t["problems"] for r in results for t in r["tried"])
log = {"teacher": TEACHER, "cards": len(results), "kept": len(kept), "candidates": n_cand, "candidates_passing": n_ok,
       "failure_reasons": fails.most_common()}
json.dump(log, open(HERE / "teacher_v4_log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
