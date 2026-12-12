# Model card: Ready tip writer (v2)

| | |
|---|---|
| **Base model** | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), open weights, Apache 2.0 |
| **Method** | Supervised fine-tuning with a LoRA adapter (rank 32, alpha 64) on Adaption AutoScientist, then merged into the base weights |
| **Runs as** | 8-bit MLX copy (4.2 GB) on a laptop, served by `mlx_lm.server` with thinking off |
| **Input** | Ready's plan card, alone: age band, test results, plan decisions (`server.build_card`) |
| **Output** | One `KEY: tip` line per decision, one sentence each, plain text |
| **Training data** | 2,356 cards from 278 real people, tips written by Qwen 3.5 397B under the app's rules and filtered (`ready_plan_sft_v4.jsonl`) |
| **Test data** | 64 cards from 32 people who appear in no training data |
| **Weights** | Not published; reproducible with the scripts in this folder and an Adaption account |

## What it does

Ready decides each plan with fixed rules in `server.py`: where to study, how big to make each chunk, whether to
mix subjects, and whether to protect sleep. This model writes only the sentence under each decision, turning
"One subject per block" into something to do this week:

```
WHERE: Choose a silent library corner and wear earplugs to block all background noise while you study.
MIXING: Focus on only one subject per block with your phone in another room until the break.
SLEEP: Set a fixed bedtime tonight and review your hardest material before sleeping without staying up late.
```

It never decides anything, and it is not a chat model. The app checks every tip before a student sees it (no
digits, no diagnoses, no IQ, no claim that the EEG shows ability) and falls back to a built-in tip if one fails.

## Results on held-out people

Every writer wrote tips for the same 64 test cards. Hosted models and the plain Qwen got the app's rules as a system
prompt, as the app sends them; the fine-tuned models got the card alone, as they were trained.

| Writer | Tips the app shows | All strict rules | Reasons correct | Cites own result | Same advice reused | Median time |
|---|---|---|---|---|---|---|
| **Ready v2** · shipped | **194/194** | **64/64** | 99% | 26% | 94% | **2.7 s** |
| Ready v1 · first fine-tune | 194/194 | 61/64 | 100% | 26% | 90% | 5.3 s |
| Qwen3.5-4B + rules · not fine-tuned | 161/194 | 47/64 | 100% | 21% | 95% | 4.6 s |
| Qwen3.5-4B, card only · not fine-tuned | 59/194 | 0/64 | 86% | 63% | 64% | 9.9 s |
| Gemma 4 31B + rules · hosted | 194/194 | 64/64 | 100% | 20% | 96% | 1.1 s |
| Qwen 3.5 397B + rules · hosted (the teacher) | 194/194 | 56/64 | 97% | 29% | 86% | 1.8 s |

**Blind pairwise judging.** A judge model from another family sees the card and two unlabeled tip sets, twice,
with the order swapped. A writer wins a card only if it wins both times; anything else is a tie.

| Judge | Comparison | Ready wins | Ties | Other wins |
|---|---|---|---|---|
| DeepSeek V4 Flash | v2 vs Gemma 4 31B | 8 | 47 | 9 |
| GLM 5.3 Flash | v2 vs Gemma 4 31B | 14 | 31 | 19 |
| DeepSeek V4 Flash | v1 vs Gemma 4 31B | 6 | 48 | 10 |

The 4B model running on a laptop is level with the 31B hosted model: 49% and 46% win rates, counting ties as half.
It also follows the strict rules on every card (the first fine-tune missed three) and answers in 2.7 seconds
(slowest 4.0 s), against 5.3 for v1. Hosted Gemma is faster in the median, but with four requests in flight it took
longer than the app's 25-second limit on 8 of 64 cards, where a student would have got the built-in tips instead.

How the columns are measured (`score_tips.py`):

- **All strict rules** (`tip_rules.check`): one plain line per decision, in order, 9–24 words, no contradiction.
- **Reasons correct**: no numbers written as words, no reason taken from a result the decision does not come from.
- **Cites own result**: the tip names the result its decision comes from (keyword check, same for every writer).
- **Same advice reused**: per decision, the share of tips containing that decision's most common three-word
  phrase, on the advice part only (before "since" or "because"). Lower means less copy-paste between students.

## Training

| | |
|---|---|
| Teacher | Qwen 3.5 397B on Adaption, thinking off, given the app's own prompt (`server.BLUEPRINT`) |
| Filter | `tip_rules.check`, up to three tries per card: 2,356 of 2,495 cards kept (3,162 answers written) |
| Base | Qwen/Qwen3.5-4B |
| Adapter | LoRA rank 32, alpha 64, dropout 0, on q, k, v, o, gate, up and down projections |
| Optimiser | learning rate 1e-4, cosine schedule to 10%, warmup 5%, 2 epochs, largest batch, loss on answers only |
| Steps | 42 |
| Loss | training 2.33 at the first step → 0.22 at step 42; held-out 0.44 at step 10 → 0.21 at step 42 (`trainer_state.json` in the downloaded adapter) |
| Platform | Adaption AutoScientist, up to two rounds; the second round it chose did not beat the first |

v1, for comparison, used Adaption's recommended settings (rank 16, alpha 32, learning rate 5e-5, one epoch, 21
steps) on 1,208 cards made with Adaptive Data, and is run with the app's rules sent alongside every card. Its
loss is not comparable with v2's, because it was measured on different data.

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
so the reason does not need to live inside the sentence. The varied ideas are worth keeping; a next version would
keep v4's idea lists and drop the reason clause.

## Limitations

- **The sound-test results on the cards are simulated.** Each card uses a real person's age-adjusted scores with
  browser-level noise, but the drop in memory with background sound is drawn around typical effects.
- **The model writes like its teacher.** Its quality is capped by Qwen 3.5 397B under the app's prompt, and it
  repeats the teacher's favourite ideas.
- **Two cards per test person.** The 64 test cards come from 32 people, so they are less independent than 64 students.
- **v1 is not cleanly held out.** It was trained before the person split and saw 24 of the 32 test people.
- **Judges are language models.** Two judges from different families agree on v2 vs Gemma, but both can share blind
  spots; no students rated these tips.
- **Adaption's own win rate does not track this task.** AutoScientist reported 0.80 for v1, 0.32 for v2, 0.27 for v3
  and 0.28 for v4. It compares each model with the untouched base model on prompts from the training data, and its
  judge does not see Ready's rules, so I did not use it to choose a model.
- **English only**, and not tested on cards outside Ready's format.
