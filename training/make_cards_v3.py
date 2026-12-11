"""Training cards v2: same format as the live app (server.build_card), built from 302 real people.

Each real person (LEMON + SRM, demo people held out) yields several cards covering the situations the
app actually produces: browser tests with the sound test, with or without EEG, full lab results, and
partial results. Percentiles come from the person's real age-adjusted scores (plus small noise for the
browser versions); the sound-test effect is simulated around typical irrelevant-sound effects.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import norm

APP = sys.argv[1]
sys.path.insert(0, APP)
import server  # noqa: E402  (uses the app's own card builder, so formats match exactly)

rng = np.random.default_rng(7)
DEMO = set(json.load(open(f"{APP}/demo_truth.json")))
CAPS = {"speed": "Processing speed", "working_memory": "Working memory", "flexibility": "Mental flexibility",
        "verbal_learning": "Verbal learning", "reasoning": "Reasoning"}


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
for path, sexmap in [("lemon_table.csv", sex_lemon), ("srm_table.csv", sex_srm)]:
    d = pd.read_csv(path, index_col=0)
    d = d[(d.quality_ok == True) & d.iaf_hz.notna() & ~d.index.isin(DEMO)]
    caps = [c for c in CAPS if c in d]
    n = age_norm(d, caps)
    for sid, r in n.iterrows():
        people.append({"sid": sid, "age": float(d.loc[sid, "age"]), "sex": sexmap.get(sid),
                       "iaf": float(d.loc[sid, "iaf_hz"]), "z": {c: r[c] for c in caps if pd.notna(r[c])}})


def sound_test(z_wm):
    silent = int(np.clip(round(28 * (0.74 + 0.12 * (z_wm if z_wm == z_wm else 0) + rng.normal(0, 0.07))), 9, 28))
    effect = int(round(rng.normal(2.5, 3.5)))
    sound = int(np.clip(silent - effect, 4, 28))
    return {"silent_pct": round(silent / 28 * 100), "sound_pct": round(sound / 28 * 100)}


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
        mem = sound_test(p["z"].get("working_memory", float("nan")))
    return caps, mem, ratio


rows = []
ALL = {"speed", "flex", "mem"}
for p in people:
    eeg = server.alpha_info(p["iaf"], p["age"], p["sex"])
    variants = [(ALL, eeg), (ALL, None), (ALL, eeg if rng.random() < .5 else None),
                (ALL - {list(ALL)[rng.integers(0, 3)]}, eeg if rng.random() < .5 else None)]
    for tests, e in variants:
        caps, mem, ratio = browser_run(p, tests)
        sleep = "under6" if rng.random() < 0.2 else "normal"
        plan = server.plan_rows(caps, mem, sleep, ratio)
        if not plan:
            continue
        rows.append(server.build_card(p["age"], caps, e, mem, plan, sleep, ratio))

df = pd.DataFrame({"prompt": rows}).drop_duplicates().reset_index(drop=True)
df.insert(0, "id", [f"plan-{i:04d}" for i in range(len(df))])
df.to_csv("ready_plan_cards_v3.csv", index=False)
print(len(people), "people ->", len(df), "unique cards")
dec = df.prompt.str.extractall(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)")
print(dec.groupby([0, 1]).size().to_string())
print("--- example ---\n" + df.prompt.iloc[0])
