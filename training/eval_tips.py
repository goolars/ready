"""Write tips for every held-out test card with one writer, then score them.

Writers:
  adaption MODEL {blueprint}          a hosted model on Adaption, given the app's writing rules (as the app does)
  local PORT {blueprint|card}         an OpenAI-compatible server on this machine (e.g. mlx_lm.server),
                                      with the rules as a system prompt, or the card alone
Scores per card: does the app accept every tip (server.parse_tips + server.tip_ok, what users would see),
does the set pass the strict rules (tip_rules.check: format, length, no contradiction), and seconds taken.

Usage: python eval_tips.py /path/to/brainprofile NAME WRITER ARGS...
Writes results/tips_NAME.json next to this script. EVAL_CARDS=ready_eval_cards_v5.json uses the larger test set (256 cards);
cards already answered in results/tips_NAME.json are kept, so only new cards are written.
"""
import sys, json, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

APP, NAME, KIND = sys.argv[1:4]
ARGS = sys.argv[4:]
HERE = Path(__file__).parent
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402
from tip_rules import check  # noqa: E402
import httpx  # noqa: E402

cards = json.load(open(HERE / os.environ.get("EVAL_CARDS", "ready_eval_cards_v4.json")))
OUT = HERE / "results" / f"tips_{NAME}.json"
kept = {r["id"]: r for r in json.load(open(OUT))["cards"]} if OUT.exists() else {}


def write(card):
    if KIND == "adaption":
        from adaption import Adaption
        model = ARGS[0]
        extra = {"reasoning": {"effort": "none"}} if model.startswith(("qwen3.5-397b", "glm", "deepseek")) else None
        return Adaption().responses.create(model=model, instructions=server.BLUEPRINT, input=card, max_output_tokens=600,
                                           temperature=0.3, timeout=120, extra_body=extra).output_text
    port, mode = ARGS
    msgs = ([{"role": "system", "content": server.BLUEPRINT}] if mode == "blueprint" else []) + [{"role": "user", "content": card}]
    r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=300,
                   json={"model": "default_model", "messages": msgs, "temperature": 0.3, "max_tokens": 400})
    return r.json()["choices"][0]["message"]["content"]


def one(c):
    t0 = time.time()
    try:
        text, err = write(c["card"]), None
    except Exception as e:
        text, err = "", f"{type(e).__name__}: {e}"
    dt = time.time() - t0
    tips = server.parse_tips(text, set(c["keys"]))
    app_ok = {k: bool(tips.get(k)) and server.tip_ok(tips[k]) for k in c["keys"]}
    _, problems = check(text, c["keys"], c["decisions"], server.tip_ok, server.parse_tips)
    return {"id": c["id"], "person": c["person"], "text": text, "tips": tips, "app_ok": app_ok,
            "strict_problems": problems, "seconds": round(dt, 2), "error": err}


workers = 4 if KIND == "adaption" else 1  # local servers answer one request at a time
with ThreadPoolExecutor(workers) as pool:
    new = dict(zip([c["id"] for c in cards if c["id"] not in kept], pool.map(one, [c for c in cards if c["id"] not in kept])))
res = [kept.get(c["id"]) or new[c["id"]] for c in cards]
os.makedirs(HERE / "results", exist_ok=True)
json.dump({"name": NAME, "writer": [KIND] + ARGS, "cards": res}, open(OUT, "w"), indent=1)
n = sum(len(r["app_ok"]) for r in res); good = sum(sum(r["app_ok"].values()) for r in res)
strict = sum(not r["strict_problems"] for r in res); secs = sorted(r["seconds"] for r in res)
print(f"{NAME}: app accepts {good}/{n} tips | strict pass {strict}/{len(res)} cards | "
      f"median {secs[len(secs) // 2]:.1f}s, p90 {secs[int(len(secs) * .9)]:.1f}s")
