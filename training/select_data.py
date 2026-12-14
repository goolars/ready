"""Step 3 of v5's data: keep the best tip per decision, favouring variety, and pair best against worse.

For every card and every decision, the tip with the highest reward (mean of the two judges) wins; among tips within
half a point of the best, the one whose wording is least used so far for that decision is taken, so the data does not
collapse onto one phrasing (Llama 3 and Deita select for quality and diversity together). A card is kept only if
every one of its tips scores at least 7 of 10 (LIMA: a smaller set of excellent answers beats a larger mixed one).

Outputs, next to this script:
  ready_v5_sft.jsonl     id, prompt (the card), completion (the chosen tips), reward
  ready_v5_train.jsonl   the same rows, prompt and completion only               -> uploaded for supervised fine-tuning
  ready_v5_pairs.jsonl   id, prompt, chosen, rejected                             -> preference training (DPO)
      rejected = a candidate at least 1.5 points below the chosen set, or one that broke a rule (most often v2's own
      samples with "one" or "first": on-policy mistakes, the most useful kind to learn against)
  ready_v5_select.json   statistics
Usage: python select_data.py [N]      N: use only the first N judged cards (v5 was trained on the first 1,372)
The judged pool ships compressed: gunzip -k reward/scores.jsonl.gz
"""
import json, os, re, random, sys
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).parent
MIN_TIP, NEAR, MARGIN = 7.0, 0.5, 1.5
# STRICT=1 (v6): what v5's blind evaluation penalised is filtered out before choosing. No reason clauses (the
# evaluation judges called them off-target or overclaiming, as with v3 and v4), and two-part decisions must name
# both parts. Outputs ready_v6_*.
STRICT = os.environ.get("STRICT") == "1"
SCORES = os.environ.get("SCORES", "scores.jsonl")  # scores_spec.jsonl: judged with the app's decision meanings (v7)
OUT = "ready_v7" if "spec" in SCORES else "ready_v6" if STRICT else "ready_v5"
REASON = re.compile(r"\b(since|because|given that)\b|\bas (you|your)\b", re.I)
PIECE = re.compile(r"\b(small|piece|pieces|few|chunk\w*|section\w*|part|parts|step\w*|idea\w*|bits?|short)\b", re.I)
WHOLE = re.compile(r"\b(whole|full|complete|entire|past.papers?|start to finish)\b", re.I)
BLOCK = re.compile(r"\b(blocks?|separate\w*|on its own|own|one topic|each topic|single topic|one subject|each subject|first)\b", re.I)
MIX = re.compile(r"\b(mix\w*|shuffl\w*|interleav\w*|across|rotate|different topics)\b", re.I)


def allowed(t, d):
    if not STRICT:
        return True
    if REASON.search(t):
        return False
    if d == "Chunk new material":
        return bool(PIECE.search(t) and WHOLE.search(t))
    if d == "Learn in blocks, review mixed":
        return bool(BLOCK.search(t) and MIX.search(t))
    return True
rng = random.Random(5)
rows = [json.loads(l) for l in (HERE / "reward" / SCORES).read_text().splitlines()]
if len(sys.argv) > 1:
    rows = rows[:int(sys.argv[1])]  # the file is append-only, in the order the cards were judged
rng.shuffle(rows)  # greedy diversity: no card order gets priority


def decisions_of(card):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)", card)}


def grams(t):
    w = re.findall(r"[a-z']+", t.lower())
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


used = defaultdict(Counter)   # decision -> trigram counts over tips chosen so far
chosen_n = Counter()
sft, pairs, stats = [], [], Counter()
writer_of_choice = Counter()
for r in rows:
    dec = decisions_of(r["card"])
    keys = r["keys"]
    cands = [c for c in r["candidates"] if c.get("clean") and c.get("tip_reward")]
    if not cands:
        stats["no scored candidate"] += 1
        continue
    pick, ok = {}, True
    for k in keys:
        tips = {}
        for c in cands:
            t = dict(l.split(": ", 1) for l in c["clean"].splitlines())[k]
            if not allowed(t, dec[k]):
                continue
            if t not in tips or c["tip_reward"][k] > tips[t][0]:
                tips[t] = (c["tip_reward"][k], c["writer"])
        if not tips:
            ok = False
            break
        best = max(v[0] for v in tips.values())
        if best < MIN_TIP:
            ok = False
            break
        near = [(t, v) for t, v in tips.items() if v[0] >= best - NEAR]
        d = dec[k]
        n = max(1, chosen_n[d])
        redundancy = lambda t: sum(used[d][g] for g in grams(t)) / (n * max(1, len(grams(t))))
        t, v = min(near, key=lambda tv: (redundancy(tv[0]) - 0.2 * (tv[1][0] - best), tv[0]))
        pick[k] = (t, v[0], v[1])
    if not ok:
        stats["dropped: a tip below 7" + (" or none allowed" if STRICT else "")] += 1
        continue
    for k, (t, s, w) in pick.items():
        used[dec[k]].update(grams(t)); chosen_n[dec[k]] += 1; writer_of_choice[w] += 1
    chosen = "\n".join(f"{k}: {pick[k][0]}" for k in keys)
    chosen_reward = sum(pick[k][1] for k in keys) / len(keys)
    sft.append({"id": r["id"], "prompt": r["card"], "completion": chosen, "reward": round(chosen_reward, 2)})
    for c in r["candidates"]:
        text = (c.get("clean") or c["text"]).strip()
        if not text or text == chosen:
            continue
        if not c.get("clean"):
            kind = "rule break (" + ("v2" if c["writer"] == "v2" else "teacher") + ")"
        elif c.get("reward") is not None and c["reward"] <= chosen_reward - MARGIN:
            kind = "lower score"
        else:
            continue
        if not c.get("clean") and c["writer"] != "v2" and re.search(r"lines for|missing|markdown|out of order", " ".join(c["problems"])):
            continue  # broken formatting from a batched request says nothing about the tips themselves
        pairs.append({"id": r["id"], "prompt": r["card"], "chosen": chosen, "rejected": text, "kind": kind})
        stats["pairs: " + kind] += 1

for name, data in [(f"{OUT}_sft.jsonl", sft), (f"{OUT}_pairs.jsonl", pairs)]:
    with open(HERE / name, "w") as f:
        for x in sorted(data, key=lambda x: x["id"]):
            f.write(json.dumps(x) + "\n")
with open(HERE / f"{OUT}_train.jsonl", "w") as f:  # the file uploaded to Adaption: prompt and completion only
    for x in sorted(sft, key=lambda x: x["id"]):
        f.write(json.dumps({"prompt": x["prompt"], "completion": x["completion"]}) + "\n")
summary = {"cards_scored": len(rows), "sft_rows": len(sft), "pairs": len(pairs),
           "mean_chosen_reward": round(sum(x["reward"] for x in sft) / max(1, len(sft)), 2),
           "chosen_tips_by_writer": dict(writer_of_choice.most_common()), **dict(stats)}
(HERE / f"{OUT}_select.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
