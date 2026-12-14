"""More cards from the same real people, the same way as make_cards_v4.py, with the same people held out.

Two uses:
  - a test set four times larger: six new cards for each of the 32 held-out people, added to their original 64, so
    blind judging has enough decisive comparisons to tell writers apart (64 cards gave v2 vs Gemma only 17)
  - fresh training cards for the preference round: ten new cards for every other person, never used before

The 32 test people are exactly the ones in ready_eval_cards_v4.json; no other person ever enters the test set.
Abilities are each person's lab scores, age-normed within their dataset (LEMON: TAP Alertness reaction time, TAP
Working Memory, Trail Making B/A; SRM: Trail Making numbers, WAIS-IV Digit Span, Trail Making switching/numbers). The EEG
line uses the person's alpha peak from Ready's own pipeline (analysis/eeg_features.py), or from their original cards.

Usage: python make_cards_v5.py /path/to/brainprofile DATA_DIR
Writes ready_eval_cards_v5.json (the 64 original test cards plus 192 new) and ready_plan_cards_v5_extra.csv
(new training cards only) next to this script.
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

APP, DATA = sys.argv[1], Path(sys.argv[2])
OUT = Path(__file__).parent
sys.path.insert(0, APP)
import server  # noqa: E402

rng = np.random.default_rng(55)
NEW_TEST, NEW_TRAIN = 6, 10
old_test = json.load(open(OUT / "ready_eval_cards_v4.json"))
TEST = {c["person"] for c in old_test}


def age_norm(df, cols):
    out = df.copy()
    A = np.c_[np.ones(len(df)), df.age, df.age ** 2]
    for c in cols:
        m = df[c].notna()
        b = np.linalg.lstsq(A[m], df.loc[m, c], rcond=None)[0]
        r = df.loc[m, c] - A[m] @ b
        out.loc[m, c] = (r - r.mean()) / r.std()
    return out


def pct(z):
    return int(np.clip(round(norm.cdf(z) * 100), 1, 99))


num = lambda s: pd.to_numeric(s, errors="coerce")
meta = pd.read_csv(DATA / "lemon/META.csv").set_index("ID")
BIDS = pd.read_csv(DATA / "lemon/name_match.csv").set_index("Initial_ID").INDI_ID  # sub-010002 -> sub-032301
lemon = pd.DataFrame({"age": meta["Age"].str.split("-").str[0].astype(float) + 2.5,
                      "sex": meta.iloc[:, 0].map({1: "female", 2: "male"})})
tap = pd.read_csv(DATA / "lemon/cognitive/TAP_Alertness/TAP-Alertness.csv").set_index("ID")
wm = pd.read_csv(DATA / "lemon/cognitive/TAP_Working_Memory/TAP-Working Memory.csv").set_index("ID")
tmt = pd.read_csv(DATA / "lemon/cognitive/TMT/TMT.csv").set_index("ID")
lemon["speed"] = -np.log(num(tap["TAP_A_6"]))
lemon["working_memory"] = num(wm["TAP_WM_6"])
lemon["flexibility"] = -np.log(num(tmt["TMT_5"]) / num(tmt["TMT_1"]))
lemon = lemon[lemon.index.isin(BIDS.index)].rename(index=BIDS)
sp = pd.read_csv(DATA / "srm/participants.tsv", sep="\t").set_index("participant_id")
srm = pd.DataFrame({"age": sp["age"].astype(float), "sex": sp["sex"].map({"f": "female", "m": "male"}),
                    "speed": -np.log(num(sp["tmt_2"])), "working_memory": num(sp["ds_tot"]),
                    "flexibility": -np.log(num(sp["tmt_4"]) / num(sp["tmt_2"]))})

iaf = {}
if (DATA / "derived/people.csv").exists():
    iaf.update(pd.read_csv(DATA / "derived/people.csv").set_index("pid").app_iaf.dropna().to_dict())
for c in old_test:  # the test people's alpha peaks as their original cards show them
    m = re.search(r"alpha rhythm: ([\d.]+) Hz", c["card"])
    if m:
        iaf.setdefault(c["person"], float(m.group(1)))

people = []
for src, d in [("lemon", lemon), ("srm", srm)]:
    d = d[d.age.notna()].replace([np.inf, -np.inf], np.nan)
    caps = ["speed", "working_memory", "flexibility"]
    n = age_norm(d, caps)
    for sid, r in n.iterrows():
        z = {c: r[c] for c in caps if pd.notna(r[c]) and np.isfinite(r[c])}
        if z:
            people.append({"pid": f"{src}:{sid}", "age": float(d.loc[sid, "age"]), "sex": d.loc[sid, "sex"],
                           "iaf": iaf.get(f"{src}:{sid}"), "z": z})


def browser_run(p, tests):  # identical to make_cards_v4.py
    caps = {c: None for c in server.CAPS}
    ratio, mem = None, None
    if "speed" in tests and "speed" in p["z"]:
        caps["Processing speed"] = pct(p["z"]["speed"] * 0.8 + rng.normal(0, 0.45))
    if "flex" in tests and "flexibility" in p["z"]:
        zb = p["z"]["flexibility"] * 0.8 + rng.normal(0, 0.45)
        caps["Mental flexibility"] = pct(zb)
        ratio = float(np.exp(server.norm_expected("tmt_log_ratio", p["age"], p["sex"]) - zb * server.NORMS["tmt_log_ratio"]["resid_sd"]))
    if "mem" in tests:
        zw = p["z"].get("working_memory", 0.0)
        silent = int(np.clip(round(28 * (0.74 + 0.12 * zw + rng.normal(0, 0.07))), 9, 28))
        sound = int(np.clip(silent - round(rng.normal(1.5, 4.5)), 4, 28))
        mem = {"silent_pct": round(silent / 28 * 100), "sound_pct": round(sound / 28 * 100)}
    return caps, mem, ratio


ALL = ("speed", "flex", "mem")


def cards_for(p, n):
    out = []
    eeg = server.alpha_info(p["iaf"], p["age"], p["sex"]) if p["iaf"] else None
    while len(out) < n:
        tests = set(ALL) if rng.random() < 0.7 else set(ALL) - {ALL[rng.integers(0, 3)]}
        caps, mem, ratio = browser_run(p, tests)
        sleep = "under6" if rng.random() < 0.2 else "normal"
        e = eeg if rng.random() < 0.5 else None
        plan = server.plan_rows(caps, mem, sleep, ratio)
        if plan:
            out.append({"person": p["pid"], "card": server.build_card(p["age"], caps, e, mem, plan, sleep, ratio),
                        "keys": [r["key"] for r in plan], "decisions": {r["key"]: r["action"] for r in plan}})
    return out


test_people = [p for p in people if p["pid"] in TEST]
assert len(test_people) == len(TEST), sorted(TEST - {p["pid"] for p in test_people})
new_test = [c for p in test_people for c in cards_for(p, NEW_TEST)]
for i, c in enumerate(new_test):
    c["id"] = f"test5-{i:03d}"
if not (OUT / "ready_eval_cards_v5.json").exists():  # the test set is fixed once made; re-runs only refresh training cards
    json.dump(old_test + new_test, open(OUT / "ready_eval_cards_v5.json", "w"), indent=1)

old_train = pd.read_csv(OUT / "ready_plan_cards_v4_train.csv")
train_people = [p for p in people if p["pid"] not in TEST]
new_train = pd.DataFrame({"prompt": [c["card"] for p in train_people for c in cards_for(p, NEW_TRAIN)]})
new_train = new_train[~new_train.prompt.isin(old_train.prompt)].drop_duplicates().reset_index(drop=True)
new_train.insert(0, "id", [f"v5-{i:04d}" for i in range(len(new_train))])
new_train.to_csv(OUT / "ready_plan_cards_v5_extra.csv", index=False)
print(f"test: {len(test_people)} people, {len(old_test)} + {len(new_test)} cards; "
      f"train: {len(train_people)} people, {len(old_train)} + {len(new_train)} cards; "
      f"EEG peak known for {sum(p['iaf'] is not None for p in people)} of {len(people)} people")
