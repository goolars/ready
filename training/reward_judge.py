"""Step 2 of v5's data: verifiers, then a reward judge, for every candidate from candidates.py.

1. Verifiers (no model involved): a candidate is out if it fails tip_rules.check (complete, in order, plain text,
   length, never contradicts its decision), gives a reason from the wrong result, misses a two-part decision's
   action, or contains a number word ("one", "first", "single", ...). These are the rules the app states; the last
   one is what cost v2 every loss to Gemma.
2. Reward judge: the candidates that pass are shown together, in a shuffled order and without their writers, to two
   judges from different families, Qwen 3.8 27B and Nemotron SEA-LION 120B (Gemma 4 was the first choice, but
   Adaption's Gemma queue took minutes per request). Each scores every tip of every candidate from 1 to
   10 against the rubric below (a short critique first, then the scores), three cards per request. Using two families evens out each judge's preference for answers like its own, and neither
   evaluation judge (DeepSeek, GLM) is involved, so the final blind test stays independent of training.

Usage: python reward_judge.py /path/to/brainprofile [N]
Writes reward/scores.jsonl (one line per card; re-running skips cards already scored).
"""
import os, sys, json, random, re, time, zlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

APP = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else None
HERE = Path(__file__).parent
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402  (loads the API key from the app's .env)
from adaption_call import respond  # noqa: E402
from tip_rules import check, reason_problems, number_words, where_claim_problems  # noqa: E402

JUDGES = ["qwen3.8-27b", "nemotron-SEA-LION-v4.8-120b-a12b"]
CARDS = [HERE / f for f in os.environ.get("CARDS", "ready_plan_cards_v4_train.csv,ready_plan_cards_v5_extra.csv").split(",")]

MUST_SAY = {  # two-part or easily blurred decisions: the tip has to name the action itself
    "Learn in blocks, review mixed": re.compile(r"\b(mix\w*|shuffl\w*|interleav\w*)", re.I),
    "Take on whole problems": re.compile(r"\b(whole|full|complete|entire|start to finish|past[- ]papers?)\b", re.I),
    "Mix topics when practising": re.compile(r"\b(mix\w*|shuffl\w*|interleav\w*|alternat\w*|several|different|older topic)", re.I),
}

RUBRIC = """You score tips written for students' study plans. Each plan's decisions are already made by fixed rules; each tip must carry out its decision.

Every candidate below has already passed automatic checks: right format and order, one sentence, sensible length, no digits
or number words, no diagnoses, no claims about the EEG. Do not judge those things again; judge how good the advice is.

Score every tip of every candidate from 1 to 10 for how useful and correct it is for THIS student:
1. Faithful: it does exactly what its decision says (both parts of a two-part decision) and never drifts to another strategy.
2. Concrete: a specific place, tool or routine the student could start this week, not vague advice.
3. Fitted: it suits this student (their age group, a short night, how the decisions combine) without inventing facts.
4. Honest: a reason, if given, comes only from the result behind that decision as the card shows it (background sound vs
   silence for WHERE, memory in silence for CHUNKS, switching for MIXING, sleep for SLEEP) and does not overstate it.
   A reason that is clumsy, beside the point or tacked on makes the tip worse, not better.
5. Clear and natural: reads like advice from a good tutor, not a template.

Tips that are equally good get equal scores. Be strict: keep 9 and 10 for tips you could not improve.
Answer for each card in order. For each card write its header line, then one line per candidate exactly in this form:
=== CARD n ===
A: <a few words of critique> | WHERE=7 CHUNKS=8 MIXING=6
B: <a few words of critique> | WHERE=9 CHUNKS=6 MIXING=8
using that card's own decision keys, and nothing else."""
CARDS_PER_REQUEST = 8  # Adaption limits requests per minute, so each request scores several cards
# SPEC=1 (v7): the judges also get what each decision means in the app (server.BLUEPRINT). v5's judges did not, so
# varied tips that drifted from a decision's meaning still scored well, and the evaluation judges, who see it, did not
# agree. Writes reward/scores_spec.jsonl.
SPEC = os.environ.get("SPEC") == "1"
if SPEC:
    MEANING = "- " + server.BLUEPRINT.split("What a good tip does for each decision")[1].split("NEVER:")[0].split("\n- ", 1)[1].strip()
    RUBRIC = RUBRIC.replace("Score every tip of every candidate",
                            "What each decision means in this app. A tip may use another idea than the one named, but it must "
                            "carry out this meaning, all of it, and the idea named is a safe, good choice:\n" + MEANING
                            + "\n\nScore every tip of every candidate", 1)
    assert "Protect your sleep: a fixed bedtime" in RUBRIC


def decisions_of(card):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)", card)}


def verify(text, dec, card=""):
    keys = list(dec)
    tips, problems = check(text, keys, dec, server.tip_ok, server.parse_tips, min_words=9, max_words=26)
    if not problems:
        problems = reason_problems(tips, dec)
        problems += [f"{k}: misses its decision" for k, t in tips.items() if dec.get(k) in MUST_SAY and not MUST_SAY[dec[k]].search(t)]
        problems += [f"{k}: number word '{w}'" for k, t in tips.items() for w in number_words(t)]
        problems += where_claim_problems(tips, card)
    clean = "\n".join(f"{k}: {tips[k]}" for k in keys) if not problems else None
    return clean, problems


def ask(judge, items):
    """items: list of (card, keys, [candidate texts]). Returns per item a list of {key: score} per candidate, or None."""
    labels = "ABCDEFGHIJ"
    parts = []
    for n, (card, keys, shown) in enumerate(items, 1):
        parts.append(f"=== CARD {n} ===\n{card.strip()}\n\n" + "\n\n".join(f"Candidate {labels[i]}:\n{t}" for i, t in enumerate(shown)))
    msg = "\n\n".join(parts)
    for attempt in range(4):
        try:
            out = respond(judge, msg, instructions=RUBRIC, max_output_tokens=500 * len(items), temperature=0, timeout=300)
            blocks = dict(re.findall(r"=== CARD (\d+) ===\s*\n(.*?)(?=\n?=== CARD \d+ ===|\Z)", out, re.S))
            res = []
            for n, (card, keys, shown) in enumerate(items, 1):
                got = {}
                for m in re.finditer(r"^\s*\**([A-J])\**\s*:(.*)$", blocks.get(str(n), ""), re.M):
                    sc = {k: int(v) for k, v in re.findall(r"\b(WHERE|CHUNKS|MIXING|SLEEP)\s*=\s*(\d+)", m.group(2))}
                    if set(keys) <= set(sc):
                        got[m.group(1)] = {k: min(10, max(1, sc[k])) for k in keys}
                res.append([got[labels[i]] for i in range(len(shown))] if all(labels[i] in got for i in range(len(shown))) else None)
            if any(r is not None for r in res):
                return res
        except Exception:
            time.sleep(3 * (attempt + 1))
    return [None] * len(items)


def prepare(cid, card, cands):
    dec = decisions_of(card)
    seen, entries = {}, []
    for c in cands:
        clean, problems = verify(c["text"], dec, card)
        e = {"writer": c["writer"], "style": c["style"], "text": c["text"], "clean": clean, "problems": problems}
        if clean and clean in seen:  # identical answers are scored once
            e["same_as"] = seen[clean]
        elif clean:
            seen[clean] = len(entries)
        entries.append(e)
    return {"id": cid, "card": card, "keys": list(dec), "candidates": entries}


def score_group(group):
    """group: prepared cards scored in one request per judge. Each judge sees its own shuffle of the candidates."""
    # a card is judged even with one rule-clean answer: the rubric scores each answer on its own (1-10 per tip), so a
    # lone answer still has to reach 7 on every tip to be kept
    todo = [g for g in group if sum(1 for e in g["candidates"] if e["clean"] and "same_as" not in e) >= 1]
    per_judge = {}
    for judge in JUDGES:
        items, orders = [], []
        for g in todo:
            judged = [i for i, e in enumerate(g["candidates"]) if e["clean"] and "same_as" not in e]
            random.Random(zlib.crc32((g["id"] + judge).encode())).shuffle(judged)
            orders.append(judged)
            items.append((g["card"], g["keys"], [g["candidates"][i]["clean"] for i in judged]))
        res = ask(judge, items) if items else []
        for g, order, r in zip(todo, orders, res):
            if r:
                per_judge.setdefault(g["id"], {})[judge] = {order[k]: r[k] for k in range(len(order))}
    for g in group:
        sc = per_judge.get(g["id"], {})
        for i, e in enumerate(g["candidates"]):
            src = e.get("same_as", i)
            e["scores"] = {j: sc[j][src] for j in sc if src in sc[j]}  # judge -> {key: score}
            if e["scores"]:
                e["tip_reward"] = {k: round(sum(s[k] for s in e["scores"].values()) / len(e["scores"]), 2) for k in g["keys"]}
                e["reward"] = round(sum(e["tip_reward"].values()) / len(g["keys"]), 2)
            else:
                e["tip_reward"], e["reward"] = None, None
    return group


if __name__ == "__main__":
    cards = pd.concat([pd.read_csv(f) for f in CARDS if f.exists()]).set_index("id").prompt
    cands = defaultdict(list)
    for f in sorted((HERE / "candidates").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            cands[r["id"]].append(r)
    out = HERE / "reward" / ("scores_spec.jsonl" if SPEC else "scores.jsonl")
    out.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    TEACHERS = {"gemma31b", "qwen27b", "nemotron", "qwen397b", "qwen397b-plain", "qwen397b-reason"}
    n_teach = lambda cs: sum(c["writer"] in TEACHERS for c in cs)
    ready = lambda cs: n_teach(cs) >= 2 or (n_teach(cs) >= 1 and any(c["writer"] == "v2" for c in cs))  # best of at least two
    ids = [i for i in cards.index if i in cands and i not in done and ready(cands[i])]
    if SPEC:
        random.Random(7).shuffle(ids)  # both card sets, in a fixed random order
    else:
        ids.sort(key=lambda i: not i.startswith("v5-"))  # cards built under the current WHERE rule first
    if N:
        ids = ids[:N]
    print(f"{len(ids)} cards to score", flush=True)
    prepared = [prepare(i, cards[i], cands[i]) for i in ids]
    groups = [prepared[k:k + CARDS_PER_REQUEST] for k in range(0, len(prepared), CARDS_PER_REQUEST)]
    with open(out, "a") as f, ThreadPoolExecutor(2) as pool:
        for group in pool.map(score_group, groups):
            for r in group:
                f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", flush=True)
