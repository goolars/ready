# Model card: Ready tip writer (v7)

| | |
|---|---|
| **Base model** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), open weights, Apache 2.0 |
| **Method** | Best-of-n data: several models answer each card, rule checks and two reward judges keep the best tip per decision. Then supervised fine-tuning with a LoRA adapter (rank 32, alpha 64) on Adaption AutoScientist, merged into the base weights |
| **Runs as** | 8-bit MLX copy (4.2 GB) on a laptop, served by `mlx_lm.server` with thinking off |
| **Input** | Ready's plan card, alone: age band, test results, plan decisions (`server.build_card`) |
| **Output** | One `KEY: tip` line per decision, one sentence each, plain text |
| **Training data** | 1,029 cards whose every tip scored 7 of 10 or more (mean 8.6) with judges who were shown what each decision means in the app (`ready_v7_train.jsonl`) |
| **Test data** | 256 cards from 32 people who appear in no training data: the original 64, and 192 under the app's current WHERE rule |
| **Replaces** | Ready v2, trained on 2,356 cards written by a single teacher |
| **Weights** | Not published; reproducible with the scripts in this folder and an Adaption account |

## What it does

Ready decides each plan with fixed rules in `server.py`: where to study, how big to make each chunk, whether to
mix subjects, and whether to protect sleep. This model writes only the sentence under each decision, turning
"One subject per block" into something to do this week. A plan from the running app:

```
MIXING: Keep your phone in another room and change subjects only at a planned break.
SLEEP: Set a fixed bedtime, especially in the week before exams, to protect your rest.
WHERE: Wear foam earplugs while reading and memorising to block out background noise.
CHUNKS: Group related facts into small clusters, recall each, then solve a full problem.
```

It never decides anything, and it is not a chat model. The app checks every tip before a student sees it (no
digits, no diagnoses, no IQ, no claim that the EEG shows ability) and falls back to a built-in tip if one fails.

## Results on held-out people

### Against v2, the model it replaces: 256 test cards

| Writer | Tips the app shows | All strict rules | No number words | Same advice reused |
|---|---|---|---|---|
| **Ready v7** · shipped | **672/672** | **256/256** | **100%** | 69% |
| Ready v6 · no reasons | 672/672 | 256/256 | 100% | 67% |
| Ready v5 · best of n | 672/672 | 255/256 | 100% | **59%** |
| Ready v2 · previous | 672/672 | 256/256 | 59% | 94% |

**Blind pairwise judging.** A judge model from another family sees the card and two unlabeled tip sets, twice,
with the order swapped. A writer wins a card only if it wins both times; anything else is a tie.

| Judge | Comparison | New model wins | Ties | v2 wins | Win rate, ties as half |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | **v7 vs v2** | **66** | 153 | 37 | **56%** |
| GLM 5.3 Flash | **v7 vs v2** | **108** | 110 | 38 | **64%** |
| DeepSeek V4 Flash | v6 vs v2 | 63 | 131 | 62 | 50% |
| DeepSeek V4 Flash | v5 vs v2 | 40 | 129 | 87 | 41% |

Both judges prefer v7 (sign test on the cards with a winner: p = 0.006 and p < 0.001), and they rarely contradict
each other: on 9 of 256 cards one picked v7 and the other v2.

**Where the lead comes from.** Mostly from the app's own rule against numbers. v2 writes "one" ("one small idea at
a time"), "first" or "single" in 41% of its tips, and both judges count that as a broken rule. On the 40 cards
where v2 used none of these words, the judges preferred v2 or called it a tie (DeepSeek 0 · 36 · 4, GLM 0 · 27 ·
13): there, v2's tips are a little fuller, often a place and a tool together. v7 also repeats itself less (69% of
its tips share their decision's most common phrase, against 94%). Its lead is on the 192 cards under the app's
current WHERE rule (DeepSeek 58 · 109 · 25, GLM 91 · 76 · 25); on the original 64 it is level (8 · 44 · 12 and
17 · 34 · 13). The breakdown is reproducible from the files in `results/`.

### The original 64 test cards, all writers

Hosted models and the plain Qwen got the app's rules as a system prompt, as the app sends them; the fine-tuned
models got the card alone, as they were trained.

| Writer | Tips the app shows | All strict rules | No number words | Same advice reused | Median time |
|---|---|---|---|---|---|
| **Ready v7** · shipped | **194/194** | **64/64** | **100%** | 73% | **2.5 s** |
| Ready v2 · previous | 194/194 | 64/64 | 60% | 94% | 2.7 s |
| Ready v1 · first fine-tune | 194/194 | 61/64 | 81% | 90% | 5.3 s |
| Qwen3.5-4B + rules · not fine-tuned | 161/194 | 47/64 | 77% | 95% | 4.6 s |
| Qwen3.5-4B, card only · not fine-tuned | 59/194 | 0/64 | 68% | 64% | 9.9 s |
| Gemma 4 31B + rules · hosted | 194/194 | 64/64 | 88% | 96% | 1.1 s |
| Qwen 3.5 397B + rules · hosted (v2's teacher) | 194/194 | 56/64 | 59% | 86% | 1.8 s |

| Judge | Comparison | Ready wins | Ties | Gemma wins |
|---|---|---|---|---|
| DeepSeek V4 Flash | **v7 vs Gemma 4 31B** | 9 | 45 | 10 |
| GLM 5.3 Flash | **v7 vs Gemma 4 31B** | 13 | 31 | 20 |
| DeepSeek V4 Flash | v2 vs Gemma 4 31B | 8 | 47 | 9 |
| GLM 5.3 Flash | v2 vs Gemma 4 31B | 14 | 31 | 19 |
| DeepSeek V4 Flash | v1 vs Gemma 4 31B | 6 | 48 | 10 |

Against Gemma 4 31B, hosted and nearly eight times larger, v7 scores like v2: 49% and 45% win rates, counting ties
as half, against 49% and 46% for v2; neither judge finds a significant difference. Hosted Gemma is faster in the
median, but with four requests in flight it took longer than the app's 25-second limit on 8 of 64 cards, where a
student would have got the built-in tips instead.

How the columns are measured (`score_tips.py`):

- **All strict rules** (`tip_rules.check`): one plain line per decision, in order, 9–24 words, no contradiction.
- **No number words**: no number written as a word ("one", "first", "single", "hours"), which the app's prompt forbids.
- **Same advice reused**: per decision, the share of tips containing that decision's most common three-word
  phrase, on the advice part only (before "since" or "because"). Lower means less copy-paste between students.

## Training

v7 is the third round of best-of-n training; v5 and v6 are below, in what did not work. Every step is a script,
described in [`README.md`](README.md):

| | |
|---|---|
| Cards | v2's training cards and 2,946 more under the app's current WHERE rule (`make_cards_v5.py`), never from the 32 test people |
| Candidates | Qwen 3.8 27B, Gemma 4 31B, Qwen 3.5 397B under three prompts, and v2's own answers (`candidates.py`) |
| Verifiers | `tip_rules.py`: format, order, length, no digits or number words, no contradiction with the decision, no false claim that sound lowered the student's recall; and in `select_data.py`, no reason clause and both halves of a two-part decision |
| Reward judges | Qwen 3.8 27B and Nemotron SEA-LION 120B score each clean tip 1–10, after reading what each decision means in the app (`SPEC=1 reward_judge.py`, 2,400 cards). They are from other families than the evaluation judges |
| Selection | per decision the best mean score, among answers within half a point the least-used wording; a card is kept only if every tip scores 7 or more: 1,029 cards (`STRICT=1 SCORES=scores_spec.jsonl select_data.py 2400`) |
| Adapter | LoRA rank 32, alpha 64, dropout 0, on q, k, v, o, gate, up and down projections |
| Optimiser | learning rate 1e-4, cosine schedule to 10%, warmup 5%, 3 epochs, largest batch, loss on answers only, 63 steps |
| Loss | training 2.63 at the first step → 0.40 at step 63; held-out 0.74 at step 15 → 0.43 at step 63 (`trainer_state.json` in the downloaded adapter) |
| Platform | Adaption AutoScientist, one round |

v2 used the same adapter and optimiser for 2 epochs (42 steps) on 2,356 cards that a single teacher, Qwen 3.5 397B
given the app's prompt, wrote and `tip_rules.check` filtered. v1 used Adaption's recommended settings (rank 16,
alpha 32, learning rate 5e-5, one epoch) on 1,208 cards made with Adaptive Data, and is run with the app's rules
sent alongside every card. Held-out losses are not comparable between versions, because each was measured on its
own data.

## What did not work: reasons inside the tip

v2 copies its teacher, and the teacher copied the one example per decision in the app's prompt: 94% of v2's tips
for a decision share the same phrase. Two more models tried to fix that, trained with the same settings so that
only the data changed.

| Model | Teacher data | Cites own result | Reasons correct | Same advice reused | vs Gemma (DeepSeek) | vs v2 (DeepSeek) |
|---|---|---|---|---|---|---|
| v3 | 2,493 cards: an assigned idea per decision, reason in the teacher's words (`teacher_tips_v5.py`) | 96% | 78% | 46% | 0 · 0 · 64 | 0 · 2 · 62 |
| v4 | 2,253 cards: assigned ideas, reasons stated only as the card shows them (`teacher_tips_v6.py`) | 84% | 100% | 48% | 2 · 8 · 54 | 3 · 11 · 50 |

Both made the advice far more varied and personal, and both lost the blind comparisons clearly. The judge's
reasons explain why. v3's reasons claimed more than the card shows ("your memory span is longer than most
people's", when the card gives no comparison for memory) and wrote numbers as words ("under six hours"). v4 fixed
that, but its reasons still read as beside the point: "because you recalled most digits in silence" does not
obviously explain "do whole past papers". A tip that simply does what its decision says was judged better than one
that also argues for it.

Ready already shows each decision's result next to its tip ("Sound cost you about 1 in 4 digits", with the bars),
so the reason does not need to live inside the sentence. v6 and v7 keep varied ideas and drop the reason clause.

## What did not work either: best of several writers, chosen by reward judges

v5 used the recipe of large post-training pipelines instead of a better teacher prompt: several writers answer
each card, rule checks drop broken answers, two reward judges (Qwen 3.8 27B and Nemotron SEA-LION 120B) score the
rest, and only the best tips are kept, favouring wording not used yet (`select_data.py`, 1,043 of 1,372 cards).

| | v5 | v2 |
|---|---|---|
| Tips with no spelled-out numbers, 256 test cards | **100%** | 59% |
| Same advice reused for a decision, 256 test cards | **59%** | 94% |
| Cards passing every strict rule | 255/256 | 256/256 |
| Blind, DeepSeek, 256 cards: v5 wins · ties · v2 wins | 40 · 129 · 87 | |
| Blind, DeepSeek, 64 cards vs Gemma 4 31B: v5 wins · ties · Gemma wins | 9 · 33 · 22 | (v2: 8 · 47 · 9) |

It is the cleanest writer on the rules and the least repetitive, and it still lost. The judges' reasons point to
one cause. To get varied advice, the candidates were written without the app's line on what each decision means
("Chunk new material: a few ideas per sitting, then close the book and recall them, then try whole problems"), and
the reward judges did not see it either. So a tip could drift ("summarise each section on an index card, then use
the cards for a full problem") and still score 8 of 10, while the evaluation judges, who see that line, marked the
drift. Some reasons also crept back in from the candidates (13% of v5's tips), with the same effect as in v3 and v4.
A reward judge that does not see the specification rewards the wrong thing: the standard way best-of-n training
goes wrong, here measured.

Each cause then got its own retrain, with nothing else changed. v6 filtered out reason clauses and tips that cover
only half of a two-part decision, and drew level with v2 (63 · 131 · 62). v7 also had the reward judges score
2,400 cards again with the app's meaning of every decision in front of them. Their scores moved a lot (r = 0.36
between the two scorings of the same 11,221 tips); the biggest drops were drifting tips such as "alternate
subjects within a practice session" under *Mix topics when practising*, which fell from 9 to 2. v7 is the
version that beat v2.

## Limitations

- **The sound-test results on the cards are simulated.** Each card uses a real person's age-adjusted scores with
  browser-level noise, but the drop in memory with background sound is drawn around typical effects.
- **The model writes like its candidates.** Its quality is capped by the models that answered the training cards
  (mostly Qwen 3.8 27B) and by what two judges preferred. About 2% of its tips copy a phrase from the idea list the
  writers were given ("study in a named quiet place"); the next data round should add that to the verifiers.
- **The lead over v2 rests on one rule.** Both judges enforce the app's ban on number words, which v2 breaks in
  41% of its tips. Where v2 kept the rule, the judges preferred v2's fuller tips.
- **Eight cards per test person.** The 256 test cards come from 32 people, so they are less independent than 256
  students.
- **v1 is not cleanly held out.** It was trained before the person split and saw 24 of the 32 test people.
- **Judges are language models.** Two judges from different families agree that v7 beats v2, but both can share
  blind spots; no students rated these tips.
- **Adaption's own win rate does not track this task.** AutoScientist reported 0.80 for v1, 0.32 for v2, 0.27 for
  v3, 0.28 for v4, 0.37 for v5, 0.35 for v6 and 0.33 for v7: the model that beat v2 scored lower than v5, which
  lost. It compares each model with the untouched base model on prompts from the training data, and its judge does
  not see Ready's rules, so I did not use it to choose a model.
- **English only**, and not tested on cards outside Ready's format.
