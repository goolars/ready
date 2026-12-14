"""How well can a short browser test decide whether someone should study in silence?

Real trial-level data: Elliott et al. 2022 (OSF kpc9d, LSU sample), serial recall of 8 digits, 21 lists in quiet and
21 with changing-state sound per person. Ready gives 4 lists of 7 digits in each condition. For each person we draw
4 quiet + 4 sound lists (Ready's test), then judge the verdict against the same person's other 17 + 17 lists.

Rules compared:
  current     sound >= 10 points worse -> silence; >= 10 points better -> add sound; else anywhere
  shrunk      empirical Bayes: the person's effect is pulled toward the average effect in proportion to how noisy
              four lists are, then: >= 2 points worse -> silence, >= 2 points better -> add sound, else anywhere

Data: download data_LSU.csv from https://osf.io/kpc9d (Elliott et al. 2022, Journal of Cognitive Psychology).
Usage: python where_rule.py data_LSU.csv [out.json]
"""
import sys, csv, json, random, statistics as st
from collections import defaultdict

csv.field_size_limit(10 ** 9)
trials = defaultdict(lambda: defaultdict(list))  # person -> condition -> % of the 8 positions recalled
with open(sys.argv[1], newline="", encoding="utf-8", errors="ignore") as f:
    rows = csv.reader(f)
    hdr = next(rows); ix = {h: i for i, h in enumerate(hdr)}
    for row in rows:
        if len(row) != len(hdr) or row[ix["span"]] in ("", "NA") or row[ix["responses"]] in ("", "NA"):
            continue
        shown, said = row[ix["span"]].split(","), row[ix["responses"]].split(",")
        if len(shown) == 8 and len(said) == 8:
            hits = sum(a.strip() == b.strip() for a, b in zip(shown, said))
            trials[(row[ix["code"]], row[ix["testing"]])][row[ix["state_stim"]]].append(hits / 8 * 100)
people = []
for k, c in trials.items():
    q, s = c.get("Q", []), c.get("Random", [])  # quiet, changing-state (random letters spoken)
    if len(q) >= 12 and len(s) >= 12:
        people.append((q, s))
print(len(people), "people with at least 12 lists in each condition")

eff = [st.mean(q) - st.mean(s) for q, s in people]
# noise of a 4-vs-4 difference, from each person's list-to-list spread
noise_var = st.mean([(st.variance(q) + st.variance(s)) / 4 for q, s in people])
full_noise = st.mean([st.variance(q) / len(q) + st.variance(s) / len(s) for q, s in people])
mu, tau2 = st.mean(eff), max(1.0, st.variance(eff) - full_noise)
print(f"average cost of sound {mu:.1f} points; spread of true effects {tau2 ** .5:.1f}; noise of a 4-vs-4 test {noise_var ** .5:.1f}")
w = tau2 / (tau2 + noise_var)
print(f"shrinkage weight on a person's own 4-vs-4 result: {w:.2f}")


def current(d, pairs):
    return "silence" if d >= 10 else "sound" if d <= -10 else "anywhere"


def shrunk(d, pairs, m=mu):
    post = m + w * (d - m)
    return "silence" if post >= 2 else "sound" if post <= -2 else "anywhere"


def shrunk_half(d, pairs):  # if Ready's users (online, synthetic sound) are hurt half as much as lab students
    return shrunk(d, pairs, mu / 2)


def loss(verdict, true):  # points of recall given up by following the verdict ("anywhere" = half the time in sound)
    return {"silence": max(0, -true), "sound": max(0, true), "anywhere": abs(true) / 2}[verdict]


rng = random.Random(7)
rules = {"current": current, "shrunk": shrunk, "shrunk, half the average cost": shrunk_half}
res = {r: {"same": 0, "n": 0, "loss": [], "counts": {}, "wrong": 0} for r in rules}
for _ in range(200):
    for q, s in people:
        iq, is_ = rng.sample(range(len(q)), len(q)), rng.sample(range(len(s)), len(s))
        a = ([q[i] for i in iq[:4]], [s[i] for i in is_[:4]])
        b = ([q[i] for i in iq[4:8]], [s[i] for i in is_[4:8]])
        rest = st.mean([q[i] for i in iq[8:]]) - st.mean([s[i] for i in is_[8:]])
        for name, rule in rules.items():
            va = rule(st.mean(a[0]) - st.mean(a[1]), list(zip(*a)))
            vb = rule(st.mean(b[0]) - st.mean(b[1]), list(zip(*b)))
            R = res[name]
            R["n"] += 1; R["same"] += va == vb; R["loss"].append(loss(va, rest))
            R["counts"][va] = R["counts"].get(va, 0) + 1
            R["wrong"] += (va == "sound" and rest >= 5) or (va == "silence" and rest <= -5)
out = {}
for name, R in res.items():
    out[name] = {"same_verdict_on_retake": round(R["same"] / R["n"], 3),
                 "points_lost": round(st.mean(R["loss"]), 2),
                 "wrong_direction": round(R["wrong"] / R["n"], 3),
                 "verdicts": {k: round(v / R["n"], 3) for k, v in sorted(R["counts"].items())}}
    print(f"{name:30s} same verdict on retake {out[name]['same_verdict_on_retake']:.0%} | points lost {out[name]['points_lost']:.1f} | "
          f"wrong direction {out[name]['wrong_direction']:.1%} | {out[name]['verdicts']}")
json.dump({"people": len(people), "mean_cost": round(mu, 2), "true_sd": round(tau2 ** .5, 2),
           "noise_sd_4v4": round(noise_var ** .5, 2), "shrinkage": round(w, 3), "rules": out},
          open(sys.argv[2] if len(sys.argv) > 2 else "where_rule.json", "w"), indent=1)
