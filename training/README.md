# Training Ready's tip writer

Ready's plan decisions come from fixed rules in `server.py`. A language model only writes the tip under each
decision. This folder holds everything used to teach a small open model, **Qwen3.5-4B**, to write those tips well
enough to replace a 31B hosted model, running on a laptop. Results and limitations are in
[`MODEL_CARD.md`](MODEL_CARD.md); every number there comes from [`results/`](results/REPORT.md).

## The task

The model gets the card the app builds (`server.build_card`) and nothing else:

```
Student, age 65-70.

Results:
- Memory for digits in order: 68% in silence, 54% with background sound (14 points lower with sound)
- Switching between tasks: 38th percentile for age (2.4x slower when switching)
- Resting EEG alpha rhythm: 10.0 Hz, 64th percentile for age (tracks age, not ability)

Plan decisions:
- WHERE: Study in silence
- CHUNKS: Chunk new material
- MIXING: One subject per block

Write one tip for each plan decision.
```

It answers with one `KEY: tip` line per decision. A good tip does exactly what its decision says, names something
concrete to do this week, and obeys the app's rules: no numbers, no diagnoses, no claim that the EEG reveals ability.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Cards | `make_cards_v4.py` | Builds cards from **310 real people** (MPI-LEMON, SRM), **split by person**: 278 for training, 32 held out (the 8 demo people and 24 drawn with seed 42). 9 cards per training person (2,495), 2 per test person (64). |
| 2. Teacher | `teacher_tips.py` | Qwen 3.5 397B on Adaption, thinking off, writes the tips under the app's own prompt. Up to three tries per card. |
| 3. Filter | `tip_rules.py` | Keeps a tip set only if it is complete, in order, plain text, 9–24 words per tip and never contradicts its decision: 2,356 of 2,495 cards. |
| 4. Fine-tune | Adaption AutoScientist | LoRA on Qwen/Qwen3.5-4B: rank 32, alpha 64, learning rate 1e-4, 2 epochs, cosine, warmup 5%. The prompt is the card alone, so the rules are learned from the data rather than read at run time. |
| 5. Merge | `download_adapter.py`, `merge_lora.py` | Downloads the best checkpoint and folds the adapter into the base weights (W ← W + alpha/r · B·A), then `mlx_lm convert -q --q-bits 8` makes a 4.2 GB copy. |
| 6. Evaluate | `eval_tips.py`, `score_tips.py`, `judge_pairs.py`, `make_report.py` | Every writer answers the 64 held-out cards; the tips are scored, judged blind in both orders by models from other families, and collected in `results/REPORT.md`. |

### The cards

Each card uses one real person's age-adjusted test scores with noise added, so results spread the way browser
tests do (reaction speed, the switching test, memory span). The difference between memory in silence and with
background sound is simulated around typical effects, wide enough to reach every decision. 70% of cards have all
three tests, 20% report a short night and 50% carry an EEG line. The format and spread are realistic; the sound
results are not measured from real people.

### Two experiments that lost

The teacher copies the one example per decision in the app's prompt, so v2's advice repeats (94% of its tips for
a decision share a phrase). Two more teachers tried to fix that, and the models trained on them used exactly v2's
settings, so only the data differed:

- `teacher_tips_v5.py` (model v3) gives each card one idea per decision from a list of 4–7, plus the result behind
  the decision, and asks for a personal reason. Five cards per request: 26 minutes for all cards, against almost
  4 hours for the first teacher.
- `teacher_tips_v6.py` (model v4) keeps the ideas but allows only reasons that the card states literally, bans
  numbers written as words, and checks that each tip names its decision's action.

Both made the advice varied and personal, and both lost clearly in blind judging, to Gemma and to v2. The judges
penalised reasons that overclaimed (v3) or read as beside the point (v4). `MODEL_CARD.md` has the numbers and the
judges' words.

## Reproduce

Needs an Adaption API key in the app's `.env` (`ADAPTION_API_KEY`), the app's requirements, and `mlx-lm` on Apple
silicon for local serving.

```bash
# from the folder holding the LEMON and SRM tables (lemon_table.csv, srm_table.csv, ...):
python /path/to/brainprofile/training/make_cards_v4.py /path/to/brainprofile
cd /path/to/brainprofile/training
python teacher_tips.py ..           # writes ready_plan_sft_v4.jsonl
# upload ready_plan_sft_v4.jsonl to Adaption (raw, prompt/completion columns) and start AutoScientist with the settings above
python download_adapter.py .. RUN_ID v2.tgz && mkdir v2 && tar -xzf v2.tgz -C v2
python merge_lora.py Qwen3.5-4B v2 ready-v2-bf16
python -m mlx_lm convert --hf-path ready-v2-bf16 --mlx-path ready-v2-q8 -q --q-bits 8
python -m mlx_lm.server --model ready-v2-q8 --port 8082 --chat-template-args '{"enable_thinking": false}'
python eval_tips.py .. ready-qwen-v2-q8 local 8082 card
python eval_tips.py .. gemma-4-31b-it adaption gemma-4-31b-it
python score_tips.py ..
python judge_pairs.py .. ready-qwen-v2-q8 gemma-4-31b-it deepseek-v4-flash
python make_report.py
```

To use it in the app, set in `.env`:

```
PROFILE_BACKEND=openai
OPENAI_BASE_URL=http://127.0.0.1:8082/v1
OPENAI_MODEL=default_model
OPENAI_PROMPT=card
```

If the local model is down or takes longer than 18 seconds, the app asks Gemma on Adaption instead, and if that
fails too it uses the built-in tips.

## Files

```
make_cards_v4.py                cards from real people, split by person
ready_plan_cards_v4_train.csv   2,495 training cards (prompts)
ready_eval_cards_v4.json        64 held-out test cards from 32 people
teacher_tips.py                 teacher with the app's prompt     -> ready_plan_sft_v4.jsonl (v2, shipped), teacher_v4_log.json
teacher_tips_v5.py              ideas and free reasons            -> ready_plan_sft_v5.jsonl (v3), teacher_v5_*.json
teacher_tips_v6.py              ideas and literal reasons         -> ready_plan_sft_v6.jsonl (v4), teacher_v6_*.json
tip_rules.py                    strict checks for filtering and scoring
download_adapter.py             downloads an AutoScientist checkpoint
merge_lora.py                   folds a LoRA adapter into the base weights (MLX)
eval_tips.py                    one writer's tips for the test cards -> results/tips_*.json
score_tips.py                   scores every writer                 -> results/scores.json
judge_pairs.py                  blind pairwise judging              -> results/judge_*.json
make_report.py                  all results in one table            -> results/REPORT.md
MODEL_CARD.md                   the shipped model, its results and limits
make_cards_v3.py, ready_plan_cards_v3.csv   v1's data (1,208 cards; only the 8 demo people held out)
```
