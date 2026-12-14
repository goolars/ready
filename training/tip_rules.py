"""Strict checks for a tip set, stricter than the app's runtime check (server.tip_ok).

Used to filter teacher answers before training and to score models in the evaluation.
A tip set passes only if every decision has exactly one plain line, each tip obeys the app's safety rules,
stays within the length the writer was asked for, and does not contradict its decision.
"""
import re

# Phrases that contradict a decision when recommended (the tip would tell the student to do the opposite).
CONTRADICTS = {
    "Study in silence": r"\b(caf[eé]s?|coffee shops?|brown noise|white noise|pink noise|lo-?fi|instrumental)\b",
    "Add background sound": r"\b(earplugs?|silent (room|library|spot|place|corner)|total silence|noise-cancel\w*)",
    "Study anywhere": r"\b(earplugs?|brown noise|white noise|caf[eé]s?|lo-?fi|(quiet|silent)(est)? (spot|corner|room|place|library|area|desk))\b",
    "Chunk new material": r"\b(one idea at a time|single idea)\b",
    "Learn in small chunks": r"\b(whole problems?|start to finish|full past[- ]papers?)\b",
    "Take on whole problems": r"\b(small chunks?|one idea at a time|tiny pieces?)\b",
    "One subject per block": r"\b(shuffle|interleav\w*|mix(ed|ing)? (topics|subjects|problem)|alternate between|rotate between)",
    "Mix topics when practising": r"\b(one subject per|single subject|without switching|only one (topic|subject))\b",
}
# A mention right after one of these is advice against the thing ("instead of hunting for quiet", "no lo-fi").
NEGATED = re.compile(r"\b(no|not|never|without|avoid\w*|block\w*|instead of|rather than|skip\w*|cut\w* out|free of|"
                     r"hunting for|searching for|looking for|mask\w*|caused by|keep\w* out|away from|turn\w* off)\b[^.;,]{0,40}$", re.I)


def contradicts(tip, decision):
    pat = CONTRADICTS.get(decision)
    return bool(pat) and any(not NEGATED.search(tip[:m.start()]) for m in re.finditer(pat, tip, re.I))


def check(text, keys, decisions, tip_ok, parse_tips, min_words=9, max_words=24):
    """Returns (tips, problems). `tips` maps key -> tip; `problems` is empty when the set passes."""
    problems = []
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if len(lines) != len(keys):
        problems.append(f"{len(lines)} lines for {len(keys)} decisions")
    if re.search(r"[*#`]|^\s*[-•]", text or "", re.M):
        problems.append("markdown")
    tips = parse_tips(text, set(keys))
    order = [m.group(1).upper() for m in (re.match(r"\s*\**\s*([A-Za-z]+)", l) for l in lines) if m]
    if [k for k in order if k in keys] != list(keys):
        problems.append("keys missing or out of order")
    for k in keys:
        t = tips.get(k)
        if not t:
            problems.append(f"{k}: missing"); continue
        if not tip_ok(t):
            problems.append(f"{k}: fails the app's safety check")
        n = len(t.split())
        if not min_words <= n <= max_words:
            problems.append(f"{k}: {n} words")
        if contradicts(t, decisions[k]):
            problems.append(f"{k}: contradicts '{decisions[k]}'")
    return tips, problems


# ---- Reasons: does a tip explain itself with the right result? -----------------------------------------------------
# Each decision comes from one result (server.plan_rows): WHERE from memory with vs. without background sound, CHUNKS
# from memory span in silence, MIXING from the switching test, SLEEP from last night's sleep. Reaction speed drives
# nothing. A tip that justifies itself with another result gives the student a false reason.
NUMBER_WORDS = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
                          r"forty|fifty|sixty|seventy|eighty|ninety|hundred|percent\w*|points?|hours?)\b", re.I)
WRONG_REASON = {
    "WHERE": re.compile(r"\b(switch\w*|reaction\w*|reflex\w*)", re.I),
    "CHUNKS": re.compile(r"\b(switch\w*|reaction\w*|reflex\w*|background sound|noise)", re.I),
    "MIXING": re.compile(r"\b(reaction\w*|reflex\w*|background sound|noise|digits?)\b", re.I),
    "SLEEP": re.compile(r"\b(switch\w*|reaction\w*|reflex\w*)", re.I),
}
ANYWHERE_WRONG = re.compile(r"\b(lower\w*|hurt\w*|improv\w*|boost\w*|raised|dropp\w*|helped)\b", re.I)
# A rough sign that the tip refers to the student's own result for that decision.
PERSONAL = {
    "WHERE": re.compile(r"\b(sound|noise)\b.{0,60}\b(recall\w*|memory|remember\w*|digits?)|"
                        r"\b(recall\w*|memory|remember\w*|digits?)\b.{0,60}\b(sound|noise)\b", re.I),
    "CHUNKS": re.compile(r"\b(memory|span|recall\w*|remember\w*|held|hold)\b", re.I),
    "MIXING": re.compile(r"\bswitch\w*", re.I),
    "SLEEP": re.compile(r"\b(slept|short night|little sleep|under six|last night|tired)\b", re.I),
}


def reason_problems(tips, decisions):
    """Problems with the reasons tips give: numbers in words, or a result the decision does not come from."""
    out = []
    for k, t in tips.items():
        if NUMBER_WORDS.search(t):
            out.append(f"{k}: number words")
        if WRONG_REASON[k].search(t) or (decisions.get(k) == "Study anywhere" and ANYWHERE_WRONG.search(t)):
            out.append(f"{k}: wrong reason")
    return out


def is_personal(key, tip):
    return bool(PERSONAL[key].search(tip))


# ---- Number words, as the blind judges read the rules -------------------------------------------------------------
# The app's rules say "no numbers". Its runtime check only blocks digits, and NUMBER_WORDS above lets "one" through,
# but both judges count every spelled-out number against a tip: all nine of v2's losses to Gemma under DeepSeek cite
# words like "one" ("read one small idea"). From v5 on, training data and scoring treat these as numbers too.
ANY_NUMBER_WORD = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|"
                             r"hundred|first|second|third|once|twice|single|half|dozen|couple|percent\w*|minutes?|hours?)\b", re.I)


def number_words(tip):
    return [m.group(0).lower() for m in ANY_NUMBER_WORD.finditer(tip)]


# ---- WHERE reasons that the card does not support ----------------------------------------------------------------
# From v5 the plan says "Study in silence" for most people, because four rounds a side cannot show one person's sound
# effect and sound lowers recall for most people (server.py, analysis/where_rule.py). So a silence tip may now sit on a
# card where this student did as well or better with sound; it must not tell them sound lowered *their* recall.
SOUND_HARM = re.compile(r"\b(lower\w*|hurt\w*|cost\w*|drop\w*|cut|cuts|reduc\w*|disrupt\w*|harm\w*|worse|weaken\w*|interfer\w*)\b", re.I)
YOUR_RESULT = re.compile(r"\byour (own )?(recall|memory|score|result|test)", re.I)


def where_claim_problems(tips, card):
    t = tips.get("WHERE")
    if not t or not card or re.search(r"\(\d+ points lower with sound\)", card):
        return []
    return ["WHERE: says sound lowered their recall, which the card does not show"] if (YOUR_RESULT.search(t) and SOUND_HARM.search(t)) else []
