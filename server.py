"""Ready: three browser tests (+ optional EEG) -> an honest, actionable study plan.

Run:  uvicorn server:app --port 8000
The plan's decisions come from fixed rules on the test results (auditable). The tips are written by a model:
  adaption  -> Adaption Responses API (needs ADAPTION_API_KEY; model from ADAPTION_MODEL)
  openai    -> any OpenAI-compatible server, e.g. our fine-tuned Qwen3.5-4B served by
               Ollama / LM Studio / vLLM / mlx (OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_LABEL,
               OPENAI_PROMPT=card for a model trained on the card alone);
               if it is down or slow and ADAPTION_API_KEY is set, the Adaption model writes the tips instead
  template  -> built-in tips (always works, used per line as fallback)
"""
import json, math, os, re, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, List

from features import extract, RecordingError

HERE = Path(__file__).parent
# Optional .env next to this file (KEY=VALUE lines), e.g. ADAPTION_API_KEY, PROFILE_BACKEND, OPENAI_BASE_URL
if (HERE / ".env").exists():
    for _line in (HERE / ".env").read_text().splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
NORMS = json.loads((HERE / "norms.json").read_text())
DEMO = {k: v for k, v in json.loads((HERE / "demo_truth.json").read_text()).items()
        if (HERE / "demo_files" / f"{k}.edf").exists()}  # sample recordings that are present
CAPS = ["Processing speed", "Working memory", "Mental flexibility", "Verbal learning", "Reasoning"]
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "25"))  # past this, the plan uses the built-in tips instead of waiting
LLM_POOL = ThreadPoolExecutor(4)
BROWSER_LATENCY_MS = float(os.getenv("BROWSER_LATENCY_MS", "65"))  # browser vs. lab button box: public browser median ~273 ms vs. LEMON young adults ~205 ms

BLUEPRINT = """You write the tips in a student's study plan. The input lists their test results and the plan decisions, which are already made.

Output one line per plan decision, in the same order, formatted exactly as:
KEY: tip
KEY is the decision's key as written in the input (WHERE, CHUNKS, MIXING or SLEEP). The tip is one sentence of 10 to 22 words that tells the student concretely what to do this week: a place, a tool or a routine. Follow the decision; do not argue with it. Make each tip fit this student, combining results where it helps (for example a quiet place and writing every step down). Plain text only: no other lines, headings, bullets, quotes or emojis.

What a good tip does for each decision (pick one idea and make it specific; never vague advice like "focus" or "stay organised"):
- Study in silence: a named quiet place or earplugs, and no songs with lyrics while learning.
- Add background sound: a café, brown noise or instrumental music, never lyrics.
- Study anywhere: pick the place that is easiest to reach, and spend the effort on testing yourself instead.
- Learn in small chunks: one idea at a time, then write it from memory before moving on.
- Chunk new material: a few ideas per sitting, then close the book and recall them, then try whole problems.
- Take on whole problems: full past-paper or textbook problems from start to finish before checking the solution.
- One subject per block: one subject per study block, phone in another room, change subject only at a break.
- Mix topics when practising: shuffle problem types in practice sets so you must choose the method yourself.
- Learn in blocks, review mixed: learn each topic on its own, then mix topics in review and practice tests.
- Protect your sleep: a fixed bedtime before exams, review the hardest material in the evening, no all-nighters.

NEVER:
- Use digits or numbers.
- Diagnose or hint at any condition (no ADHD, dyslexia, autism, dementia, depression, giftedness, disorder, deficit, impairment).
- Mention IQ or intelligence.
- Say the EEG or alpha rhythm shows, predicts or explains ability.
- Use fatalistic language (born with, wired for, can't, always will be)."""

BANNED = re.compile(r"\b(adhd|dyslexi|autis|dementia|depress|gifted|disorder|deficit|impair|iq\b|intelligence|wired for|born with)", re.I)


def ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def pct(z):
    return int(min(99, max(1, round(ncdf(z) * 100))))


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def female_weight(sex):
    """1 = female, 0 = male, 0.5 = not given (average of both norms)."""
    return {"female": 1.0, "male": 0.0}.get((sex or "").lower(), 0.5)


def norm_expected(key, age, sex):
    n = NORMS[key]
    return n["intercept"] + n["slope_per_year"] * age + n.get("female", 0.0) * female_weight(sex)


def alpha_info(f, age, sex=None):
    """The alpha rhythm as Ready reports it: its centre of gravity, which repeats between recordings better than the
    peak alone (retest SD 0.32 vs 0.47 Hz), placed among people of the same age and sex. percentile_range is where
    the person's usual value most likely sits (plus or minus one retest SD), since one recording cannot pin it down."""
    key = "alpha_cog" if f.get("alpha_cog_hz") else "iaf"
    hz, n = f.get("alpha_cog_hz") or f["iaf_hz"], NORMS[key]
    expected = norm_expected(key, age, sex)
    z, e = (hz - expected) / n["resid_sd"], n["retest_sd"] / n["resid_sd"]
    return {"alpha_hz": hz, "iaf_hz": f["iaf_hz"], "expected_for_age_hz": round(expected, 2),
            "percentile_for_age": pct(z), "percentile_range": [pct(z - e), pct(z + e)],
            "retest_variation_hz": round(n["retest_sd"], 2)}


def rt_percentile(rt_ms, age, sex=None):
    lab_equiv = max(120.0, rt_ms - BROWSER_LATENCY_MS)
    z = (math.log(lab_equiv) - norm_expected("rt_log_ms", age, sex)) / NORMS["rt_log_ms"]["resid_sd"]
    return pct(-z)  # faster = higher percentile


def tmt_percentile(ratio, age, sex=None):
    """Trail making: time for the switching part (B) / time for the plain part (A). Lower = more flexible."""
    z = (math.log(max(ratio, 0.5)) - norm_expected("tmt_log_ratio", age, sex)) / NORMS["tmt_log_ratio"]["resid_sd"]
    return pct(-z)


def context_notes(sleep, caffeine, alphabet=None, has_tmt=False):
    """One-line notes on how to read today's results. Short sleep is handled as a plan row instead."""
    notes = []
    if alphabet == "other" and has_tmt:
        notes.append("Your first language uses another script and the switching test uses A, B, C, so your switching result may read low.")
    if sleep == "over9":
        notes.append("Long sleep can leave you groggy, so your speed may read a little low.")
    if caffeine == "more":
        notes.append("Extra caffeine can speed up reactions, so your speed may read a little high.")
    return notes


# ---- The plan: decisions are fixed rules on the results; only the tips are written by the model ----

# Background sound and recall, from 131 people with 21 lists in each condition (Elliott et al. 2022, OSF kpc9d):
# sound cost 12 points on average with a true person-to-person spread of 8; a 4-vs-4 test adds 18 points of chance.
SOUND_COST_MEAN = 6.0  # half the lab cost: Ready runs online with synthetic chatter, which disrupts less than speech
SOUND_WEIGHT = 8.4 ** 2 / (8.4 ** 2 + 18.5 ** 2)  # how much of a person's own 4-vs-4 difference is signal (~0.17)


def round_pairs(rounds):
    """Pair the i-th silent round with the i-th sound round (the test runs them in ABBA order)."""
    sil = [r["hits"] for r in rounds if not r.get("sound")]
    snd = [r["hits"] for r in rounds if r.get("sound")]
    return list(zip(sil, snd))


def plan_rows(caps: Dict[str, Optional[int]], mem: Optional[dict], sleep=None, tmt_ratio=None, rounds=None) -> List[dict]:
    """Rows in fixed order (WHERE, CHUNKS, MIXING, SLEEP); `priority` says how much each one should change the routine."""
    rows = []
    if mem:
        s, n = mem["silent_pct"], mem["sound_pct"]
        d = s - n  # 10 points ~ 3 of 28 digits
        pairs = round_pairs(rounds) if rounds else []
        # Four rounds a side cannot measure one person's sound effect: chance alone moves the difference by ~18 points,
        # and retakes agree only half the time. So the person's result is weighed against what is known about everyone
        # (analysis/where_rule.py): sound costs most people recall, and almost nobody recalls more with it.
        post = SOUND_COST_MEAN + SOUND_WEIGHT * (d - SOUND_COST_MEAN)
        if post >= 2:
            r = ("Study in silence", "Use the quiet floor of the library or earplugs, and skip music with lyrics while you learn.")
            if d >= 10:
                impact, prio = f"Sound cost you about 1 in {max(2, round(s / d))} digits", d / 10
            elif d > 0:
                impact, prio = f"{d} points lower with sound, as for most people", 0.3
            else:
                impact, prio = "Too close to call in four rounds, and sound lowers recall for most people", 0.3
        elif post <= -2:
            r = ("Add background sound", "Try a café or brown noise in your headphones, and keep lyrics out of it.")
            impact, prio = f"You recalled {-d} points more with sound", -d / 12
        else:
            r = ("Study anywhere", "Sound didn't hold you back, so pick whatever place is easiest to get to.")
            impact, prio = f"You recalled {-d} points more with sound", 0.2
        same = sum(a > b for a, b in pairs) if d > 0 else sum(b > a for a, b in pairs) if d < 0 else None
        viz = {"type": "bars", "silent": s, "sound": n, "impact": impact}
        if pairs and same is not None:
            viz["consistency"] = f"{'Lower' if d > 0 else 'Higher'} with sound in {same} of {len(pairs)} round pairs"
        rows.append({"key": "WHERE", "label": "Where", "action": r[0], "tip": r[1], "priority": prio, "viz": viz})
    wm = caps.get("Working memory")
    if mem or wm is not None:
        s = mem["silent_pct"] if mem else None
        big = s >= 86 if s is not None else wm >= 60
        small = s < 65 if s is not None else wm < 40
        if big:
            r = ("Take on whole problems", "Work multi-step problems from start to finish before you check your notes or the solution.")
        elif small:
            r = ("Learn in small chunks", "Split each topic into a few short points, write every step down and sketch diagrams.")
        else:
            r = ("Chunk new material", "Learn new topics in small pieces, then practise whole problems once the pieces click.")
        viz = {"type": "digits", "held": round(s * 7 / 100, 1)} if s is not None else {"type": "scale", "pct": wm, "caption": f"Working memory, {ordinal(wm)} percentile"}
        prio = ((75 - s) / 10 if s is not None else (50 - wm) / 15) if small else (0.1 if big else 0.3)
        rows.append({"key": "CHUNKS", "label": "Chunk size", "action": r[0], "tip": r[1], "priority": prio, "viz": viz})
    flex = caps.get("Mental flexibility")
    if flex is not None:
        if flex < 40:
            r = ("One subject per block", "Put your phone in another room, keep one tab open and finish one subject before starting the next.")
        elif flex >= 60:
            r = ("Mix topics when practising", "Shuffle problem types within a practice session, which helps you pick the right method on exams.")
        else:
            r = ("Learn in blocks, review mixed", "Learn each new topic on its own, then mix topics together when you review.")
        cap = f"{ordinal(flex)} percentile for your age" + (f" · {tmt_ratio:.1f}× slower when switching" if tmt_ratio else "")
        prio = (50 - flex) / 15 if flex < 40 else (0.2 if flex >= 60 else 0.4)
        rows.append({"key": "MIXING", "label": "Switching", "action": r[0], "tip": r[1], "priority": prio,
                     "viz": {"type": "scale", "pct": flex, "caption": cap}})
    if sleep == "under6":
        rows.append({"key": "SLEEP", "label": "Sleep", "action": "Protect your sleep", "priority": 1.5,
                     "tip": "Memories settle while you sleep, so get a full night before exams and retake these tests rested.",
                     "viz": {"type": "text", "value": "< 6 h", "caption": "Sleep last night"}})
    return rows


def build_card(age, caps: Dict[str, Optional[int]], eeg: Optional[dict], mem: Optional[dict], rows: List[dict],
               sleep=None, tmt_ratio=None):
    lo = int(age // 5 * 5)
    L = [f"Student, age {lo}-{lo + 5}.", "", "Results:"]
    if mem:
        d = mem["silent_pct"] - mem["sound_pct"]
        diff = f"{d} points lower with sound" if d > 0 else (f"{-d} points higher with sound" if d < 0 else "no difference")
        L.append(f"- Memory for digits in order: {mem['silent_pct']}% in silence, {mem['sound_pct']}% with background sound ({diff})")
    if caps.get("Working memory") is not None:
        L.append(f"- Working memory: {ordinal(caps['Working memory'])} percentile for age")
    if caps.get("Mental flexibility") is not None:
        L.append(f"- Switching between tasks: {ordinal(caps['Mental flexibility'])} percentile for age"
                 + (f" ({tmt_ratio:.1f}x slower when switching)" if tmt_ratio else ""))
    if caps.get("Processing speed") is not None:
        L.append(f"- Reaction speed: {ordinal(caps['Processing speed'])} percentile for age")
    if eeg:
        L.append(f"- Resting EEG alpha rhythm: {eeg.get('alpha_hz', eeg['iaf_hz']):.1f} Hz, {ordinal(eeg['percentile_for_age'])} percentile for age "
                 "(tracks age, not ability)")
    if sleep == "under6":
        L.append("- Slept under 6 hours last night")
    L += ["", "Plan decisions:"] + [f"- {r['key']}: {r['action']}" for r in rows]
    L += ["", "Write one tip for each plan decision."]
    return "\n".join(L)


SOUND_HARM = re.compile(r"\b(lower\w*|hurt\w*|cost\w*|drop\w*|cut|cuts|reduc\w*|disrupt\w*|harm\w*|worse|weaken\w*|interfer\w*)\b", re.I)
YOUR_RESULT = re.compile(r"\byour (own )?(recall|memory|score|result|test)", re.I)


def tip_true(key, t, mem):
    """A WHERE tip may not tell a student that sound lowered their recall when their own result does not show it
    (the plan says "Study in silence" for most people, including some who did as well or better with sound)."""
    if key != "WHERE" or not mem or mem["silent_pct"] - mem["sound_pct"] > 0:
        return True
    return not (YOUR_RESULT.search(t) and SOUND_HARM.search(t))


def tip_ok(t):
    words = len(t.split())
    return 6 <= words <= 32 and not re.search(r"\d", t) and not BANNED.search(t)


def parse_tips(text, keys):
    tips = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*[-*•]?\s*\**\s*([A-Za-z]+)\s*\**\s*[:\-–—]\s*(.+)$", line)
        if m and m.group(1).upper() in keys and m.group(1).upper() not in tips:
            t = m.group(2).strip().strip("*").strip().strip('"').strip()
            tips[m.group(1).upper()] = t if t.endswith((".", "!")) else t + "."
    return tips


def llm_tips(card):
    backend = os.getenv("PROFILE_BACKEND", "adaption" if os.getenv("ADAPTION_API_KEY") else "template")
    if backend == "openai":
        import httpx
        model = os.getenv("OPENAI_MODEL", "ready-qwen3.5-4b")
        # OPENAI_PROMPT=card sends the card alone, for a model fine-tuned to know the rules (v2 and later)
        rules = [] if os.getenv("OPENAI_PROMPT") == "card" else [{"role": "system", "content": BLUEPRINT}]
        try:
            # a short timeout leaves time for the hosted fallback below before the plan gives up on models
            r = httpx.post(os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1") + "/chat/completions",
                           timeout=float(os.getenv("OPENAI_TIMEOUT_S", "18")),
                           json={"model": model, "temperature": 0.3, "max_tokens": 400,
                                 "messages": rules + [{"role": "user", "content": card}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"], os.getenv("OPENAI_LABEL", model)
        except Exception:
            if not os.getenv("ADAPTION_API_KEY"):
                raise
            backend = "adaption"  # local model down or busy: the hosted model writes this plan's tips
    if backend == "adaption":
        from adaption import Adaption
        model = os.getenv("ADAPTION_MODEL", "gemma-4-31b-it")
        r = Adaption().responses.create(model=model, instructions=BLUEPRINT, input=card, max_output_tokens=1500, temperature=0.3)
        return r.output_text, f"{model} via Adaption"
    return None, None


app = FastAPI(title="Ready")
# CORS_ORIGINS lets another site use this server, e.g. the GitHub Pages copy asking a hosted copy for the model's tips
if os.getenv("CORS_ORIGINS"):
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.environ["CORS_ORIGINS"].split(",") if o.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.post("/api/eeg")
async def eeg(file: UploadFile = File(...), age: float = Form(...), sex: str = Form("")):
    suffix = Path(file.filename or "x.edf").suffix.lower()
    if suffix not in (".edf", ".bdf", ".csv"):
        raise HTTPException(400, "Upload an EDF or BDF file, or a Muse CSV export (Mind Monitor).")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
    try:
        f = await run_in_threadpool(extract, tmp.name)  # keeps the server responsive for other visitors
    except RecordingError as e:
        raise HTTPException(400, f"Couldn't use this recording: {e}.")
    except Exception:
        raise HTTPException(400, "Couldn't read this file. Upload a resting EEG recording as EDF or BDF, or a Muse CSV from Mind Monitor.")
    finally:
        os.unlink(tmp.name)
    out = {"features": f, "quality_ok": f["quality_ok"], "quality_issues": f["quality_issues"]}
    if f["quality_ok"]:
        out["alpha"] = alpha_info(f, age, sex)
    return out


class ProfileReq(BaseModel):
    age: float
    sex: Optional[str] = None              # female / male / None (prefer not to say)
    sleep: Optional[str] = None            # under6 / normal / over9 (last night, i.e. before today's tests)
    caffeine: Optional[str] = None         # none / usual / more (today)
    alphabet: Optional[str] = None         # latin / other (script of the first language; matters for the switching test)
    eeg: Optional[dict] = None             # alpha_info() result
    rt_ms: Optional[float] = None          # browser reaction-time median
    tmt_ratio: Optional[float] = None      # browser trail making: time B / time A
    lab_percentiles: Optional[Dict[str, int]] = None  # optional real lab results
    mem_silent: Optional[float] = None     # share of digits recalled in order, silent rounds (0-1)
    mem_sound: Optional[float] = None      # same, rounds with background sound (0-1)
    mem_rounds: Optional[List[Dict[str, int]]] = None  # [{"sound": 0/1, "hits": 0-7}] in the order played


@app.post("/api/profile")
def profile(req: ProfileReq):
    caps = {c: None for c in CAPS}
    if req.lab_percentiles:
        caps.update({c: v for c, v in req.lab_percentiles.items() if c in caps})
    if req.rt_ms:
        caps["Processing speed"] = rt_percentile(req.rt_ms, req.age, req.sex)
    if req.tmt_ratio:
        caps["Mental flexibility"] = tmt_percentile(req.tmt_ratio, req.age, req.sex)
    mem = None
    if req.mem_silent is not None and req.mem_sound is not None:
        mem = {"silent_pct": round(req.mem_silent * 100), "sound_pct": round(req.mem_sound * 100)}
    rows = plan_rows(caps, mem, req.sleep, req.tmt_ratio, req.mem_rounds)
    card = build_card(req.age, caps, req.eeg, mem, rows, req.sleep, req.tmt_ratio)
    writer, note = None, ""
    if rows:
        try:
            text, model = LLM_POOL.submit(llm_tips, card).result(timeout=LLM_TIMEOUT_S)
            if model:
                tips = parse_tips(text, {r["key"] for r in rows})
                used = 0
                for r in rows:
                    t = tips.get(r["key"])
                    if t and tip_ok(t) and tip_true(r["key"], t, mem):
                        r["tip"] = t; used += 1
                writer = model if used else None
                if used < len(rows):
                    note = f"{len(rows) - used} of {len(rows)} tips from built-in rules (model output missing or failed the safety check)."
        except Exception as e:
            note = f"Model unavailable ({type(e).__name__}); tips from built-in rules."
    shown = sorted(rows, key=lambda r: -r["priority"])  # what to change first
    for i, r in enumerate(shown):
        r["start"] = i == 0 and r["priority"] >= 1 and len(shown) > 1
    return {"plan": shown,
            "speed": {"rt_ms": req.rt_ms, "percentile": caps["Processing speed"]} if caps["Processing speed"] is not None else None,
            "memory": mem, "context_notes": context_notes(req.sleep, req.caffeine, req.alphabet, bool(req.tmt_ratio)),
            "card": card, "writer": writer, "note": note}


@app.get("/api/demo")
def demo_list():
    return [{"id": k, "age": v["age"], "sex": v.get("sex")} for k, v in DEMO.items()]


@app.post("/api/demo/{sid}")
def demo_run(sid: str, age: Optional[float] = None, sex: Optional[str] = None):
    """A sample recording; with `age` (and `sex`) it is scored for the person taking the tests, like their own file."""
    if sid not in DEMO:
        raise HTTPException(404)
    f = extract(str(HERE / "demo_files" / f"{sid}.edf"))
    age, sex = (age, sex or None) if age else (DEMO[sid]["age"], DEMO[sid].get("sex"))
    a = alpha_info(f, age, sex) if f["quality_ok"] else None
    return {"id": sid, "age": age, "sex": sex, "features": f, "alpha": a, "lab_percentiles": DEMO[sid]["percentiles"]}


@app.get("/api/meta")
def meta():
    return {"norms": NORMS, "writer": os.getenv("PROFILE_BACKEND", "adaption" if os.getenv("ADAPTION_API_KEY") else "template")}


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")
