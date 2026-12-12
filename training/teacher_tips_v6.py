"""Teacher answers for v6: varied, personal and literal.

v6 fixes what a blind judge held against the model trained on v5 (v3): reasons that claimed more than the card shows
("your memory span is longer than most people's", when the card gives no comparison for memory), a seven-point
drop called "little difference", numbers written as words ("under six hours"), and ideas that drifted from their
decision ("timed practice" for "Take on whole problems"). Reasons now say only what the card states, comparisons
with other people appear only where the card gives a percentile, and every idea names its decision's action.

What v5 introduced:

The v4 teacher saw the app's prompt, which gives one example idea per decision, and copied it: 98% of its
"One subject per block" tips said "phone in another room". Here every card gets one idea per decision, drawn at
random from a list of evidence-based options (IDEAS below), and the teacher must tie the tip to the student's own
results in words. The student model never sees the idea or these instructions: it is trained on the card alone,
so it learns the whole spread of ideas and when each kind of result calls for which.

Five cards go in each request (Adaption queues more than about four requests at a time, so batching is what makes
the run fast). Every tip set goes through tip_rules.check; cards that fail are sent again, up to three rounds.

Usage: python teacher_tips_v5.py /path/to/brainprofile [N]   (N: pilot on the first N cards)
Writes ready_plan_sft_v6.jsonl (id, prompt, completion), teacher_v6_ideas.json and teacher_v6_log.json next to this script.
"""
import sys, json, random, re
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

APP = sys.argv[1]
HERE = Path(__file__).parent
sys.path.insert(0, APP); sys.path.insert(0, str(HERE))
import server  # noqa: E402  (loads the API key from the app's .env)
from tip_rules import check, reason_problems  # noqa: E402
from adaption import Adaption  # noqa: E402

TEACHER = "qwen3.5-397b"
BATCH = 5
client = Adaption()
rng = random.Random(6)

IDEAS = {
    "Study in silence": [
        "a named quiet place such as a library silent floor or an empty classroom",
        "foam earplugs while reading and memorising",
        "noise-cancelling headphones with nothing playing",
        "keep songs and podcasts for breaks, never while learning",
        "agree quiet study hours with the people you live with",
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
        "pick the place that is easiest to reach and start straight away",
        "use short waits and commutes for flashcards",
        "rotate between a few places, which can help recall later",
        "skip hunting for the perfect spot and spend that effort on testing yourself",
        "keep a small study kit in your bag so any table works",
    ],
    "Learn in small chunks": [
        "one idea at a time, then write it from memory before moving on",
        "flashcards that hold one fact each",
        "short sessions that end with a quick recall",
        "split each chapter into short sections and quiz yourself after each",
        "explain each idea out loud in your own words before the next",
        "a small sketch or diagram for each idea",
    ],
    "Chunk new material": [
        "a few related ideas per sitting, close the book and recall them, then try a whole problem",
        "group related facts into small clusters, recall each cluster, then try a full problem",
        "read a worked example, then solve a similar problem on your own",
        "summarise each section on one index card, then use the cards for a full problem",
        "learn a short set of ideas, test yourself, then link them in a practice question",
    ],
    "Take on whole problems": [
        "full past-paper or textbook problems from start to finish before checking the solution",
        "timed full past papers under exam conditions",
        "a full textbook problem set without looking at the worked examples",
        "end-of-chapter problems without looking at the worked examples",
        "work a whole problem, then explain the complete solution out loud as if teaching a friend",
    ],
    "One subject per block": [
        "one subject per block, phone in another room, change subject only at a break",
        "a weekly timetable that gives each block a single subject",
        "close every tab and app that is not for the current subject",
        "before each break, write where you stopped so restarting is quick",
        "finish one subject's work before opening another, switching only at a planned break",
        "a website blocker during each study block",
    ],
    "Mix topics when practising": [
        "shuffle problem types in practice sets so you must choose the method yourself",
        "one flashcard deck that mixes several subjects",
        "practice sets that pull questions from several chapters",
        "start each session with a few questions from an older topic",
        "alternate between subjects within a practice session",
    ],
    "Learn in blocks, review mixed": [
        "learn each topic on its own, then mix topics in review",
        "a mixed quiz across the week's topics at the end of each week",
        "mixed practice tests in the last weeks before exams",
        "separate notes per topic, but shuffled flashcards when reviewing",
    ],
    "Protect your sleep": [
        "a fixed bedtime, especially in the week before exams",
        "review the hardest material in the evening, then sleep on it",
        "no all-nighters before exams",
        "screens off well before bed",
        "no coffee after lunch on study days",
        "the same wake-up time every day, weekends included",
    ],
}

# The result each decision comes from in the app (server.plan_rows). Reaction speed drives no decision.
REASON = {  # what the card itself shows, for each decision the app can make; no comparison the card does not give
    "Study in silence": "their recall was lower with background sound than in silence",
    "Add background sound": "their recall was higher with background sound than in silence",
    "Study anywhere": "their recall changed only slightly with background sound",
    "Take on whole problems": "they recalled most of the digits in order in silence",
    "Chunk new material": "some digits slipped even in silence",
    "Learn in small chunks": "many digits slipped even in silence",
    "One subject per block": "switching between tasks slowed them more than most people their age",
    "Mix topics when practising": "they switched between tasks more easily than most people their age",
    "Learn in blocks, review mixed": "their switching speed was typical for their age",
    "Protect your sleep": "they had a short night",
}

INSTRUCTIONS = server.BLUEPRINT.split("What a good tip does")[0] + """For every card you also get, for each decision, what the student's own result says and one assigned idea. Build the tip around its idea and make it specific.

Make every tip personal: give the reason from the student's own result in a short clause, saying only what their card shows, using only the result given for that decision (never reaction speed, never another decision's result, never the EEG or alpha rhythm). Never compare the student with other people unless their card gives a percentile for that result. Describe results without numbers of any kind, written or spelled out: say "your recall dropped with sound", not "by twenty points" or "under six hours". Lead with the action in most tips and keep the reason to a short clause; vary the wording so tips do not all start or end the same way. Each tip is one sentence of 12 to 24 words.

You get several cards at once. Answer every card in order, starting each with its header line exactly as given (=== CARD n ===), followed only by its KEY: tip lines.

NEVER:""" + server.BLUEPRINT.split("NEVER:")[1] + "\n- Mention the EEG, alpha rhythm or brain waves in a tip.\n- Write numbers as words (two, six, twenty and so on) or mention percentiles, points or hours."

# Decisions with two parts, or an easily blurred action: the tip must name the action itself.
MUST_SAY = {
    "Learn in blocks, review mixed": re.compile(r"\b(mix\w*|shuffl\w*|interleav\w*)", re.I),
    "Take on whole problems": re.compile(r"\b(whole|full|complete|entire|start to finish|past papers?)\b", re.I),
    "Mix topics when practising": re.compile(r"\b(mix\w*|shuffl\w*|interleav\w*|alternat\w*|several|different|older topic)", re.I),
}


def misses_decision(tips, dec):
    return [f"{k}: misses its decision" for k, t in tips.items() if dec.get(k) in MUST_SAY and not MUST_SAY[dec[k]].search(t)]


def decisions_of(card):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"- (WHERE|CHUNKS|MIXING|SLEEP): (.+)", card)}


def ask(text, temperature):
    for _ in range(3):
        try:
            return client.responses.create(model=TEACHER, instructions=INSTRUCTIONS, input=text,
                                           max_output_tokens=400 * BATCH, temperature=temperature, timeout=240,
                                           extra_body={"reasoning": {"effort": "none"}}).output_text
        except Exception:
            continue
    return ""


def teach(batch, temperature):
    """batch: list of (id, card, ideas). Returns {id: (completion or None, problems)}."""
    parts = []
    for i, (_, card, ideas) in enumerate(batch, 1):
        assigned = "\n".join(f"- {k} ({d}): their result: {REASON[d]}; idea: {ideas[d]}"
                             for k, d in decisions_of(card).items())
        parts.append(f"=== CARD {i} ===\n{card.strip()}\n\nAssigned ideas:\n{assigned}")
    text = ask("\n\n".join(parts), temperature)
    answers = dict(re.findall(r"=== CARD (\d+) ===\s*\n(.*?)(?=\n?=== CARD \d+ ===|\Z)", text, re.S))
    out = {}
    for i, (cid, card, _) in enumerate(batch, 1):
        dec = decisions_of(card); keys = list(dec)
        answer = answers.get(str(i), "").strip()
        tips, problems = check(answer, keys, dec, server.tip_ok, server.parse_tips, min_words=9, max_words=26)
        if not problems:
            problems = reason_problems(tips, dec) + misses_decision(tips, dec)
        out[cid] = ("\n".join(f"{k}: {tips[k]}" for k in keys) if not problems else None, problems)
    return out


if __name__ == "__main__":
    cards = pd.read_csv(HERE / "ready_plan_cards_v4_train.csv")
    if len(sys.argv) > 2:
        cards = cards.head(int(sys.argv[2]))
    todo = []
    for row in cards.itertuples():
        ideas = {d: rng.choice(IDEAS[d]) for d in decisions_of(row.prompt).values()}
        todo.append((row.id, row.prompt, ideas))
    prompt_of = {cid: card for cid, card, _ in todo}
    ideas_of = {cid: ideas for cid, _, ideas in todo}
    done, fails, rounds = {}, Counter(), []
    for temperature in (0.7, 0.8, 0.9):  # failed cards go round again, re-batched
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda b: teach(b, temperature), batches))
        retry = []
        for res in results:
            for cid, (completion, problems) in res.items():
                if completion:
                    done[cid] = completion
                else:
                    fails.update(p.split(":")[-1].strip() if ":" in p else p for p in problems)
                    retry.append(cid)
        rounds.append({"sent": len(todo), "kept": len(todo) - len(retry)})
        print(rounds[-1], flush=True)
        todo = [t for t in todo if t[0] in set(retry)]
        if not todo:
            break
    with open(HERE / "ready_plan_sft_v6.jsonl", "w") as f:
        for cid, completion in done.items():
            f.write(json.dumps({"id": cid, "prompt": prompt_of[cid], "completion": completion}) + "\n")
    with open(HERE / "teacher_v6_ideas.json", "w") as f:
        json.dump({cid: ideas_of[cid] for cid in done}, f)
    log = {"teacher": TEACHER, "batch": BATCH, "cards": len(prompt_of), "kept": len(done), "rounds": rounds,
           "failure_reasons": fails.most_common()}
    (HERE / "teacher_v6_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))
