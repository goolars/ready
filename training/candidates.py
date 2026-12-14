"""Step 1 of v5's data: several candidate tip sets per training card, from several writers (best-of-n).

v2 learned from a single teacher answer per card. Frontier post-training (Llama 3's rejection sampling, Tulu 3,
Qwen3's strong-to-weak distillation) instead samples several answers per prompt, filters them with verifiers, and
keeps the one a reward model prefers. This script makes the candidates; `reward_judge.py` scores them and
`select_data.py` keeps the best one per card for fine-tuning and pairs best against worse for preference training.

Writers, chosen so that neither evaluation judge's family (DeepSeek, GLM) writes or scores any training data:
  qwen397b         Qwen 3.5 397B (the first cards only: it is several times slower than the others on Adaption)
  gemma31b         Gemma 4 31B
  qwen27b          Qwen 3.8 27B
                   Each request asks, at random, for action-only tips or for an action plus a short reason taken
                   from the student's own result.
  v2               Ready v2 itself, sampled at temperature 0.9 from the card alone (on-policy candidates, which
                   make the strongest "rejected" answers for preference training)

Every teacher request carries eight cards, and each card gets one idea per decision drawn at random from IDEAS, so
that the candidates differ in what they suggest, not only in wording. No idea or instruction contains a number word:
v2's teacher copied "one idea at a time" from its prompt, and the judges count "one" as a number.

Usage: python candidates.py /path/to/brainprofile WRITER [N]     (WRITER: one of the names above, or v2)
Appends to candidates/WRITER.jsonl; re-running skips cards already done.
"""
import os, sys, json, random, re, time, zlib, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

APP, WRITER = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else None
HERE = Path(__file__).parent
CARDS = HERE / os.environ.get("CARDS", "ready_plan_cards_v4_train.csv")  # CARDS=ready_plan_cards_v5_extra.csv for the second round
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402  (loads the API key from the app's .env)

MODELS = {"qwen397b": "qwen3.5-397b", "qwen397b-plain": "qwen3.5-397b", "qwen397b-reason": "qwen3.5-397b", "gemma31b": "gemma-4-31b-it",
          "qwen27b": "qwen3.8-27b", "nemotron": "nemotron-SEA-LION-v4.8-120b-a12b"}
BATCH = 8  # cards per request: Adaption runs only a few requests at a time per account, so fewer, larger requests are faster

IDEAS = {
    "Study in silence": [
        "a named quiet place such as a library silent floor or an empty classroom",
        "foam earplugs while reading and memorising",
        "noise-cancelling headphones with nothing playing",
        "songs and podcasts kept for breaks, never while learning",
        "quiet study hours agreed with the people you live with",
        "study early in the morning before home gets noisy",
        "notification sounds off and the phone on silent",
    ],
    "Add background sound": [
        "a café or a busy common room",
        "brown noise at low volume",
        "an instrumental playlist without lyrics",
        "rain or nature sounds",
        "the same instrumental playlist every session as a cue to start",
        "the group area of the library, or studying with a friend nearby",
    ],
    "Study anywhere": [
        "the place that is easiest to reach, starting straight away",
        "short waits and commutes used for flashcards",
        "rotating between a few places, which can help recall later",
        "no hunting for the perfect spot: spend that effort on testing yourself",
        "a small study kit in your bag so any table works",
    ],
    "Learn in small chunks": [
        "each idea on its own, then write it from memory before moving on",
        "flashcards that each hold a fact",
        "short sessions that end with a quick recall",
        "each chapter split into short sections, with a self-quiz after each",
        "explain each idea out loud in your own words before the next",
        "a small sketch or diagram for each idea",
    ],
    "Chunk new material": [
        "a few related ideas per sitting, close the book and recall them, then try a whole problem",
        "related facts grouped into small clusters, each recalled, then a full problem",
        "a worked example read closely, then a similar problem solved alone",
        "each section summarised on an index card, then the cards used for a full problem",
        "a short set of ideas learned, a self-test, then a practice question that links them",
    ],
    "Take on whole problems": [
        "full past-paper or textbook problems from start to finish before checking the solution",
        "full past papers under exam conditions",
        "a full textbook problem set without looking at the worked examples",
        "end-of-chapter problems without looking at the worked examples",
        "a whole problem, then the complete solution explained out loud as if teaching a friend",
    ],
    "One subject per block": [
        "each study block for its own subject, phone in another room, changing subject only at a break",
        "a weekly timetable that gives every block its own subject",
        "every tab and app closed that is not for the current subject",
        "before each break, a note of where you stopped so restarting is quick",
        "a subject's work finished before another is opened, switching only at a planned break",
        "a website blocker during each study block",
    ],
    "Mix topics when practising": [
        "problem types shuffled in practice sets so you must choose the method yourself",
        "a flashcard deck that mixes several subjects",
        "practice sets that pull questions from several chapters",
        "each session started with a few questions from an older topic",
        "subjects alternated within a practice session",
    ],
    "Learn in blocks, review mixed": [
        "each topic learned on its own, then topics mixed in review",
        "a mixed quiz across the week's topics at the end of each week",
        "mixed practice tests in the last weeks before exams",
        "separate notes per topic, but shuffled flashcards when reviewing",
    ],
    "Protect your sleep": [
        "a fixed bedtime, especially in the week before exams",
        "the hardest material reviewed in the evening, then slept on",
        "no all-nighters before exams",
        "screens off well before bed",
        "no coffee after lunch on study days",
        "the same wake-up time every day, weekends included",
    ],
}
REASON = {  # what the card itself shows for each decision; the only reason a tip may give
    "Study in silence": "their recall was lower with background sound than in silence",
    "Add background sound": "their recall was higher with background sound than in silence",
    "Study anywhere": "background sound barely changed their recall",
    "Take on whole problems": "they recalled most of the digits in order in silence",
    "Chunk new material": "some digits slipped even in silence",
    "Learn in small chunks": "many digits slipped even in silence",
    "One subject per block": "switching between tasks slowed them more than most people their age",
    "Mix topics when practising": "they switched between tasks more easily than most people their age",
    "Learn in blocks, review mixed": "their switching was typical for their age",
    "Protect your sleep": "they had a short night",
}

def reason_for(card, decision):
    """The reason a tip may give. Since v5 the plan says "Study in silence" whenever four rounds cannot show that sound
    is harmless for this student, so a silence card may show no drop, or a better score with sound."""
    if decision != "Study in silence":
        return REASON[decision]
    m = re.search(r"\((\d+) points lower with sound\)", card)
    if m and int(m.group(1)) >= 10:
        return REASON[decision]
    if m:
        return "their recall was a little lower with background sound, as it is for most people"
    return ("background sound lowers recall for most people, and a short test cannot rule that out for them "
            "(their own score was not lower with sound, so never say it was; a plain action without a reason is fine)")


HEAD = server.BLUEPRINT.split("What a good tip does")[0].replace(
    "The tip is one sentence of 10 to 22 words", "The tip is one sentence of 11 to 22 words")
NEVER = server.BLUEPRINT.split("NEVER:")[1] + (
    "\n- Write any number as a word, including one, first, once, single, half, two or twenty. For \"One subject per block\""
    " say \"each block for its own subject\" or \"stay with a subject until the break\"; for a small piece say \"a few ideas\""
    " or \"each idea on its own\"."
    "\n- Mention the EEG, alpha rhythm, brain waves, reaction speed, percentiles, points, minutes or hours.")
STYLE = {
    "plain": "Write the action only: what to do, where or with what, and when. No reason clause.",
    "reason": ("Lead with the action, then add a short clause with the reason taken from the student's own result for that"
               " decision, saying only what their card shows (for example \"since background sound lowered your recall\")."
               " Never compare the student with other people unless the card gives a percentile for that result."),
}


def instructions(style):
    return (HEAD + "For each card you also get, for each decision, what the student's own result says and an assigned"
            " idea. Build the tip around its idea, make it specific to this student (their age group, and the other"
            " decisions on the card where they combine naturally), and vary the wording from card to card.\n"
            + STYLE[style] + "\n\nYou get several cards at once. Answer every card in order, starting each with its"
            " header line exactly as given (=== CARD n ===), followed only by its KEY: tip lines.\n\nNEVER:" + NEVER)


def decisions_of(card):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)", card)}


_client = None


def ask_adaption(model, instr, text, temperature):
    from adaption_call import respond
    return respond(model, text, instructions=instr, max_output_tokens=250 * BATCH, temperature=temperature)


def teacher_batch(batch, rng):
    style = {"qwen397b-plain": "plain", "qwen397b-reason": "reason"}.get(WRITER, rng.choice(["plain", "plain", "reason"]))
    parts = []
    for i, (_, card, ideas) in enumerate(batch, 1):
        assigned = "\n".join(f"- {k} ({d}): their result: {reason_for(card, d)}; idea: {ideas[d]}" for k, d in decisions_of(card).items())
        parts.append(f"=== CARD {i} ===\n{card.strip()}\n\nAssigned ideas:\n{assigned}")
    text = ask_adaption(MODELS[WRITER], instructions(style), "\n\n".join(parts), 0.8)
    answers = dict(re.findall(r"=== CARD (\d+) ===\s*\n(.*?)(?=\n?=== CARD \d+ ===|\Z)", text, re.S))
    return [{"id": cid, "writer": WRITER, "style": style, "ideas": ideas, "text": answers.get(str(i), "").strip()}
            for i, (cid, _, ideas) in enumerate(batch, 1)]


def v2_sample(item):
    cid, card, _ = item
    body = json.dumps({"model": "default_model", "messages": [{"role": "user", "content": card}],
                       "temperature": 0.9, "top_p": 0.95, "max_tokens": 220}).encode()
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:8082/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=300))
            return {"id": cid, "writer": "v2", "style": "card", "ideas": None, "text": r["choices"][0]["message"]["content"].strip()}
        except Exception:
            time.sleep(2)
    return {"id": cid, "writer": "v2", "style": "card", "ideas": None, "text": ""}


if __name__ == "__main__":
    cards = pd.read_csv(CARDS)
    if N:
        cards = cards.head(N)
    out = HERE / "candidates" / f"{WRITER}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done[r["id"]] = done.get(r["id"], 0) + 1
    rng = random.Random(zlib.crc32(WRITER.encode()))
    need = 2 if WRITER == "v2" or (WRITER == "qwen27b" and "extra" in CARDS.name) else 1
    todo = []
    for row in cards.itertuples():
        for _ in range(need - done.get(row.id, 0)):
            ideas = {d: rng.choice(IDEAS[d]) for d in decisions_of(row.prompt).values()}
            todo.append((row.id, row.prompt, ideas))
    print(f"{WRITER}: {len(todo)} candidates to write ({CARDS.name})", flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(8 if WRITER == "v2" else 2) as pool:
        if WRITER == "v2":
            jobs = pool.map(v2_sample, todo)
            for r in jobs:
                if r["text"]:
                    f.write(json.dumps(r) + "\n"); f.flush()
        else:
            batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
            for rows in pool.map(lambda b: teacher_batch(b, random.Random(zlib.crc32(b[0][0].encode()))), batches):
                for r in rows:
                    if r["text"]:  # a failed request is left out, so the next run asks again
                        f.write(json.dumps(r) + "\n")
                f.flush()
    print("done", flush=True)
