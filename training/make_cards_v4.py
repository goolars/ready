"""Training and test cards v4, split by person.

Same card format as the live app (server.build_card). Each real person (MPI-LEMON + SRM) yields several cards
covering what the app actually produces: all three browser tests or two of them, with or without an EEG line,
with or without a short night. Percentiles come from the person's real age-adjusted scores plus browser-level
noise; the sound-test effect is simulated around typical irrelevant-sound effects, wide enough to reach every
decision.

People, not cards, are split: the 8 demo people and 24 more are held out entirely, so no test person is ever
seen in training.

Usage (from the folder holding lemon_table.csv, srm_table.csv, srm_participants.tsv, lemon/participants.csv):
    python make_cards_v4.py /path/to/brainprofile
Writes ready_plan_cards_v4_train.csv and ready_eval_cards_v4.json next to this script.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

APP = sys.argv[1]
OUT = Path(__file__).parent
sys.path.insert(0, APP)
import server  # noqa: E402  (the app's own card builder, so formats match exactly)

rng = np.random.default_rng(42)
DEMO = json.load(open(f"{APP}/demo_truth.json"))
VARIANTS_TRAIN, VARIANTS_TEST, EXTRA_TEST_PEOPLE = 9, 2, 24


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


sex_lemon = pd.read_csv("lemon/participants.csv", index_col=0).iloc[:, 0].map({1: "female", 2: "male"})
sex_srm = pd.read_csv("srm_participants.tsv", sep="\t").set_index("participant_id").sex.map({"f": "female", "m": "male"})

people = []
for src, path, sexmap in [("lemon", "lemon_table.csv", sex_lemon), ("srm", "srm_table.csv", sex_srm)]:
    d = pd.read_csv(path, index_col=0)
    d = d[(d.quality_ok == True) & d.iaf_hz.notna()]
    caps = [c for c in ["speed", "working_memory", "flexibility"] if c in d]
    n = age_norm(d, caps)
    for sid, r in n.iterrows():
        people.append({"pid": f"{src}:{sid}", "demo": src == "srm" and sid in DEMO, "age": float(d.loc[sid, "age"]),
                       "sex": sexmap.get(sid), "iaf": float(d.loc[sid, "iaf_hz"]),
                       "z": {c: r[c] for c in caps if pd.notna(r[c])}})

pool = [p for p in people if not p["demo"]]
test_extra = set(rng.choice([p["pid"] for p in pool], EXTRA_TEST_PEOPLE, replace=False))
for p in people:
    p["split"] = "test" if p["demo"] or p["pid"] in test_extra else "train"


def browser_run(p, tests):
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
        sound = int(np.clip(silent - round(rng.normal(1.5, 4.5)), 4, 28))  # wide: reaches silence, sound and anywhere
        mem = {"silent_pct": round(silent / 28 * 100), "sound_pct": round(sound / 28 * 100)}
    return caps, mem, ratio


ALL = ("speed", "flex", "mem")
train, test = [], []
for p in people:
    eeg = server.alpha_info(p["iaf"], p["age"], p["sex"])
    for v in range(VARIANTS_TRAIN if p["split"] == "train" else VARIANTS_TEST):
        tests = set(ALL) if rng.random() < 0.7 else set(ALL) - {ALL[rng.integers(0, 3)]}
        caps, mem, ratio = browser_run(p, tests)
        sleep = "under6" if rng.random() < 0.2 else "normal"
        e = eeg if rng.random() < 0.5 else None
        plan = server.plan_rows(caps, mem, sleep, ratio)
        if not plan:
            continue
        card = server.build_card(p["age"], caps, e, mem, plan, sleep, ratio)
        row = {"person": p["pid"], "card": card, "keys": [r["key"] for r in plan],
               "decisions": {r["key"]: r["action"] for r in plan}}
        (train if p["split"] == "train" else test).append(row)

tr = pd.DataFrame({"prompt": [r["card"] for r in train]}).drop_duplicates().reset_index(drop=True)
tr.insert(0, "id", [f"v4-{i:04d}" for i in range(len(tr))])
tr.to_csv(OUT / "ready_plan_cards_v4_train.csv", index=False)
for i, r in enumerate(test):
    r["id"] = f"test-{i:03d}"
json.dump(test, open(OUT / "ready_eval_cards_v4.json", "w"), indent=1)

n_train_people = sum(p["split"] == "train" for p in people)
print(f"{len(people)} people: {n_train_people} train, {len(people) - n_train_people} test (8 demo + {EXTRA_TEST_PEOPLE})")
print(f"{len(tr)} unique training cards, {len(test)} test cards")
dec = tr.prompt.str.extractall(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)")
print(dec.groupby([0, 1]).size().to_string())
