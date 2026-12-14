"""Does a resting EEG say anything about processing speed, working memory or switching once age is known?

Reads DATA_DIR/derived/features.csv (eeg_features.py) and the two datasets' test scores, and writes
analysis/results.json, analysis/RESULTS.md and DATA_DIR/derived/people.csv (one row per person, for the training cards).

Abilities (higher = better), each from the dataset's own lab tests:
  speed            LEMON: TAP Alertness median reaction time, no warning tone (-log ms)
                   SRM:   D-KEFS Trail Making condition 2, numbers only (-log s)
  working_memory   LEMON: TAP Working Memory, correct matches
                   SRM:   WAIS-IV Digit Span total
  flexibility      both: Trail Making switching time / plain time (-log ratio)

Methods, chosen so that a null result means something:
  1. Reliability of every EEG measure from the 42 SRM people recorded twice: ICC(2,1), absolute agreement.
  2. Partial correlations of each EEG measure with each ability, controlling age, age squared and sex; 95% CIs; a Bayes
     factor for the null (Jeffreys' exact test on the partial correlation, Wetzels & Wagenmakers 2012); and an
     equivalence test (TOST) against r = +/-0.2, the smallest link that could justify telling a student anything.
  3. Prediction with all EEG measures together: 10 x 5-fold cross-validation, reporting out-of-sample R^2 for age, age
     squared and sex alone and the gain when ridge regression on the EEG is added (fitted inside each training fold:
     no leakage), with a 200-permutation test that shuffles the EEG between people. And across countries: trained on
     LEMON, tested on SRM, and the reverse.
  Bayes factors are given under the default prior and under a prior that expects small effects (stretched beta,
  width 1/3), and equivalence is tested against r = +/-0.2 and +/-0.1 (Lakens 2018).

Usage: python analyse.py DATA_DIR
"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, integrate
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

DATA = Path(sys.argv[1])
HERE = Path(__file__).parent
rng = np.random.default_rng(0)
F = pd.read_csv(DATA / "derived" / "features.csv")
_bids = pd.read_csv(DATA / "lemon/name_match.csv").set_index("Initial_ID").INDI_ID
F.loc[F.dataset == "lemon", "subject"] = F.loc[F.dataset == "lemon", "subject"].map(lambda s: _bids.get(s, s))

# ---- people and abilities ----------------------------------------------------------------------------------------
meta = pd.read_csv(DATA / "lemon/META.csv").set_index("ID")
BIDS = pd.read_csv(DATA / "lemon/name_match.csv").set_index("Initial_ID").INDI_ID  # sub-010002 -> sub-032301
lo = meta["Age"].str.split("-").str[0].astype(float)
lemon = pd.DataFrame({"age": lo + 2.5, "sex": meta.iloc[:, 0].map({1: "female", 2: "male"})})
tap = pd.read_csv(DATA / "lemon/cognitive/TAP_Alertness/TAP-Alertness.csv").set_index("ID")
wm = pd.read_csv(DATA / "lemon/cognitive/TAP_Working_Memory/TAP-Working Memory.csv").set_index("ID")
tmt = pd.read_csv(DATA / "lemon/cognitive/TMT/TMT.csv").set_index("ID")
num = lambda s: pd.to_numeric(s, errors="coerce")
lemon["speed"] = -np.log(num(tap["TAP_A_6"]))
lemon["working_memory"] = num(wm["TAP_WM_6"])
lemon["flexibility"] = -np.log(num(tmt["TMT_5"]) / num(tmt["TMT_1"]))
lemon = lemon[lemon.index.isin(BIDS.index)].rename(index=BIDS)
srm_p = pd.read_csv(DATA / "srm/participants.tsv", sep="\t").set_index("participant_id")
srm = pd.DataFrame({"age": srm_p["age"].astype(float), "sex": srm_p["sex"].map({"f": "female", "m": "male"}),
                    "speed": -np.log(num(srm_p["tmt_2"])), "working_memory": num(srm_p["ds_tot"]),
                    "flexibility": -np.log(num(srm_p["tmt_4"]) / num(srm_p["tmt_2"]))})
ABILITIES = ["speed", "working_memory", "flexibility"]

EEG = {"app_iaf": "Alpha peak (Ready today)", "rob_iaf": "Alpha peak (robust)", "rob_cog": "Alpha centre of gravity",
       "rob_exponent": "Aperiodic exponent", "rob_offset": "Aperiodic offset", "rob_alpha_pw": "Alpha peak power",
       "rob_rel_theta": "Relative theta", "rob_rel_alpha": "Relative alpha", "rob_rel_beta": "Relative beta"}

t1 = F[F.session == "t1"].copy()
ok = t1.app_quality_ok.astype(str).eq("True") & t1.app_iaf.notna() & t1.rob_iaf.notna() & t1.error.isna() if "error" in t1 else \
    t1.app_quality_ok.astype(str).eq("True") & t1.app_iaf.notna() & t1.rob_iaf.notna()
t1 = t1[ok]
people = []
for ds, tab in [("lemon", lemon), ("srm", srm)]:
    d = t1[t1.dataset == ds].set_index("subject").join(tab, how="inner")
    d["dataset"] = ds
    people.append(d)
P = pd.concat(people)
P = P[P.age.notna()].replace([np.inf, -np.inf], np.nan)  # a zero time in a test file would give log(0)
res = {"n_people": int(len(P)), "n_by_dataset": P.dataset.value_counts().to_dict()}


# ---- 1. reliability ------------------------------------------------------------------------------------------------
def icc21(a, b):
    x = np.c_[a, b]; n, k = x.shape
    gm = x.mean(); msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


srm_all = F[(F.dataset == "srm")].pivot_table(index="subject", columns="session",
                                               values=[c for c in F.columns if c.startswith(("app_", "rob_", "rob90_")) and F[c].dtype != object])
rel = {}
for col in ["app_iaf", "app_cog", "rob_iaf", "rob_iaf_medspec", "rob_cog", "rob90_iaf", "rob90_cog", "app_exponent", "rob_exponent",
            "rob90_exponent", "rob_alpha_pw", "rob_rel_alpha"]:
    if (col, "t2") not in srm_all:
        continue
    d = srm_all[[(col, "t1"), (col, "t2")]].dropna()
    if len(d) < 10:
        continue
    a, b = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
    rel[col] = {"n": int(len(d)), "icc": round(float(icc21(a, b)), 3), "r": round(float(np.corrcoef(a, b)[0, 1]), 3),
                "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 3)}
res["reliability"] = rel


# ---- 2. partial correlations, Bayes factors, equivalence -----------------------------------------------------------
def covars(d):
    """Intercept, age, age^2 and sex; fitted separately per dataset when several are pooled (their tests, devices and
    age ranges differ, so one shared age curve would leave dataset-specific age effects in both variables)."""
    base = lambda x: np.c_[np.ones(len(x)), x.age, x.age ** 2, (x.sex == "female").astype(float)]
    if "dataset" not in d or d.dataset.nunique() < 2:
        return base(d)
    return np.hstack([base(d) * (d.dataset == ds).to_numpy(float)[:, None] for ds in sorted(d.dataset.unique())])


def resid(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ b


def bf10(r, n, kappa=1.0):
    """Bayes factor for a correlation against rho = 0, with a stretched-beta prior of width kappa on rho (Ly, Verhagen &
    Wagenmakers 2016): kappa = 1 is the default uniform prior; kappa = 1/3 expects small effects, which is the honest
    prior when looking for small links. Likelihood from Jeffreys' approximation to the exact distribution of r."""
    a = 1 / kappa
    lognorm = (2 * a - 1) * math.log(2) + math.lgamma(a) * 2 - math.lgamma(2 * a)
    f = lambda rho: math.exp((n - 1) / 2 * math.log1p(-rho ** 2) - (n - 1.5) * math.log1p(-rho * r)
                             + (a - 1) * math.log1p(-rho ** 2) - lognorm)
    val, _ = integrate.quad(f, -1, 1, limit=200, points=[r])
    return val


def partial(d, x, y):
    m = d[[x, y]].notna().all(1)
    d = d[m]
    X = covars(d)
    n_cov = X.shape[1] - 1
    rx, ry = resid(d[x].to_numpy(float), X), resid(d[y].to_numpy(float), X)
    r = float(np.corrcoef(rx, ry)[0, 1]); n = len(d)
    se = 1 / math.sqrt(n - 3 - n_cov)
    z = math.atanh(r)
    ci = (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se))
    p = 2 * (1 - stats.norm.cdf(abs(z) / se))
    tost = lambda r0: max(1 - stats.norm.cdf((z + math.atanh(r0)) / se), stats.norm.cdf((z - math.atanh(r0)) / se))
    raw = float(np.corrcoef(d[x], d[y])[0, 1])
    return {"n": n, "raw_r": round(raw, 3), "partial_r": round(r, 3), "ci95": [round(ci[0], 3), round(ci[1], 3)],
            "p": round(p, 4), "bf01": round(1 / bf10(r, n - n_cov), 2), "bf01_small_prior": round(1 / bf10(r, n - n_cov, 1 / 3), 2),
            "equivalent_within_0.2": bool(tost(0.2) < 0.05), "equivalent_within_0.1": bool(tost(0.1) < 0.05)}


pc = {}
for ds in ["lemon", "srm", "pooled"]:
    d = P if ds == "pooled" else P[P.dataset == ds]
    if ds == "pooled":  # abilities z-scored within each dataset (different tests), dataset as a covariate via z-scoring
        d = d.copy()
        for a in ABILITIES + list(EEG):
            d[a] = d.groupby("dataset")[a].transform(lambda s: (s - s.mean()) / s.std())
    pc[ds] = {a: {f: partial(d, f, a) for f in EEG} for a in ABILITIES}
    # Benjamini-Hochberg q over every measure x ability pair in this dataset (27 tests)
    cells = [(a, f) for a in ABILITIES for f in EEG]
    ps = np.array([pc[ds][a][f]["p"] for a, f in cells])
    order = np.argsort(ps)
    q = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
    for (a, f), qq in zip([cells[i] for i in order], q):
        pc[ds][a][f]["q_fdr"] = round(float(min(qq, 1.0)), 4)
res["partial_correlations"] = pc
res["age_correlations"] = {f: round(float(P[[f, "age"]].dropna().corr().iloc[0, 1]), 3) for f in EEG}


# ---- 3. prediction ---------------------------------------------------------------------------------------------------
def cv_gain(d, a, reps=10, perms=200):
    """Out-of-sample R^2 of age + age^2 + sex, and how much the EEG measures add to it (ridge on the EEG, fitted to what
    age and sex leave unexplained in the training fold only). Permutation test: EEG rows shuffled across people, which
    keeps every link between age, sex and ability intact (in the spirit of Freedman & Lane)."""
    m = d[[a] + list(EEG)].notna().all(1)
    d = d[m]
    y, X = d[a].to_numpy(float), d[list(EEG)].to_numpy(float)
    C = covars(d)  # per-dataset age, age^2 and sex when pooled

    def run(X, seed):
        p0, p1 = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            b = np.linalg.lstsq(C[tr], y[tr], rcond=None)[0]
            p0[te] = C[te] @ b
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            mdl = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[tr] - mu) / sd, y[tr] - C[tr] @ b)
            p1[te] = p0[te] + mdl.predict((X[te] - mu) / sd)
        sst = ((y - y.mean()) ** 2).sum()
        return 1 - ((y - p0) ** 2).sum() / sst, 1 - ((y - p1) ** 2).sum() / sst
    runs = np.array([run(X, s) for s in range(reps)])
    r2_age, r2_both = runs.mean(0)
    gain = r2_both - r2_age
    null = np.array([np.subtract(*run(X[rng.permutation(len(X))], 100 + i)[::-1]) for i in range(perms)])
    return {"n": int(len(d)), "r2_age_sex": round(float(r2_age), 3), "r2_with_eeg": round(float(r2_both), 3),
            "r2_gain": round(float(gain), 3), "p_perm": round(float((null >= gain).mean()), 4)}


def transfer(train, test, a):
    out = []
    for d in (train, test):
        d = d[[a, "age", "sex"] + list(EEG)].dropna().copy()
        X = covars(d)
        d[a] = resid(d[a].to_numpy(float), X)
        for f in EEG:
            d[f] = resid(d[f].to_numpy(float), X)
            d[f] = (d[f] - d[f].mean()) / d[f].std()
        d[a] = (d[a] - d[a].mean()) / d[a].std()
        out.append(d)
    tr, te = out
    mdl = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(tr[list(EEG)], tr[a])
    return round(float(np.corrcoef(mdl.predict(te[list(EEG)]), te[a])[0, 1]), 3)


def zwithin(d):  # the two datasets use different tests and devices: put every measure on a within-dataset z scale
    d = d.copy()
    for c in ABILITIES + list(EEG):
        d[c] = d.groupby("dataset")[c].transform(lambda s: (s - s.mean()) / s.std())
    return d


res["prediction"] = {ds: {a: cv_gain(zwithin(P) if ds == "pooled" else P[P.dataset == ds], a) for a in ABILITIES}
                     for ds in ["lemon", "srm", "pooled"]}
L, S = P[P.dataset == "lemon"], P[P.dataset == "srm"]
res["transfer"] = {a: {"lemon_to_srm": transfer(L, S, a), "srm_to_lemon": transfer(S, L, a)} for a in ABILITIES}
# smallest correlation this sample could detect with 80% power (two-sided alpha .05)
res["min_detectable_r_80pct"] = {ds: round(math.tanh((1.96 + 0.84) / math.sqrt(n - 6)), 3)
                                 for ds, n in [("lemon", len(L)), ("srm", len(S)), ("pooled", len(P))]}

# ---- norms for the alpha peak, both pipelines -------------------------------------------------------------------------
norms = {}
for col in ["app_iaf", "app_cog", "rob_iaf", "rob_cog"]:
    d = P[[col, "age", "sex"]].dropna()
    X = np.c_[np.ones(len(d)), d.age, (d.sex == "female").astype(float)]
    b = np.linalg.lstsq(X, d[col].to_numpy(float), rcond=None)[0]
    r = d[col].to_numpy(float) - X @ b
    norms[col] = {"intercept": round(float(b[0]), 4), "slope_per_year": round(float(b[1]), 5), "female": round(float(b[2]), 4),
                  "resid_sd": round(float(r.std(ddof=3)), 4), "n": int(len(d))}
    if (col, "t2") in srm_all:  # within-person spread between two recordings: how far a single reading can be off
        pr = srm_all[[(col, "t1"), (col, "t2")]].dropna().to_numpy(float)
        norms[col]["retest_sd"] = round(float(np.std(pr[:, 0] - pr[:, 1], ddof=1) / math.sqrt(2)), 4)
        norms[col]["retest_n"] = int(len(pr))
res["iaf_norms"] = norms

(HERE / "results.json").write_text(json.dumps(res, indent=1))
P.reset_index(names="subject").assign(pid=lambda d: d.dataset + ":" + d.subject)[
    ["pid", "dataset", "subject", "age", "sex", "app_iaf", "app_cog", "rob_iaf"] + ABILITIES].to_csv(DATA / "derived" / "people.csv", index=False)
print(json.dumps({k: res[k] for k in ["n_people", "n_by_dataset", "reliability", "min_detectable_r_80pct"]}, indent=1))
