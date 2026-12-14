<p align="center">
  <a href="https://goolars.github.io/ready/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.png">
      <img src="docs/hero-light.png" alt="Ready. How do you study best? Start, 3 minutes, or see an example. Above a drawn brain: your cognitive performance and your brain's alpha rhythm." width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://goolars.github.io/ready/"><img src="docs/btn-try.png" height="48" alt="Try Ready live"></a>
  &nbsp;
  <a href="https://goolars.github.io/ready/pitch/"><img src="docs/btn-pitch.png" height="48" alt="Watch the 55-second pitch"></a>
</p>

<p align="center">
  <b>310</b> people analysed &nbsp;·&nbsp; <b>2</b> countries &nbsp;·&nbsp; <b>3</b> browser tests &nbsp;·&nbsp; <b>2,495</b> training cards &nbsp;·&nbsp; <b>137</b> sign-ups
</p>

<p align="center">
  <a href="https://goolars.github.io/ready/pitch/"><img src="docs/demo.gif" width="820" alt="Ready in action: the landing page, an EEG upload, the memory test with sound, the switching test and the finished study plan"></a>
  <br>
  <sub>Highlights from the pitch. <a href="https://goolars.github.io/ready/pitch/">Watch all 55 seconds with sound</a>.</sub>
</p>

Ready turns about three minutes of browser tests into a study plan built on your own numbers: where to study, how big to make each chunk, and whether to mix subjects. Add a resting EEG recording and you also see your alpha rhythm, compared with people your age.

The live site runs entirely in your browser. Nothing to install, and your recordings and results never leave your device.

## Three tests, about three minutes

<p align="center"><img src="docs/tests.png" width="900" alt="The EEG upload, speed, memory and switching screens"></p>

| Test | What you do | What it decides |
|---|---|---|
| **Memory, with and without sound** | Recall 7 digits in order, 8 rounds. Half the rounds play background sound. | **Where** you study. Four rounds a side swing by about 18 points on chance alone, so your difference is weighed against a lab study of 131 people in which background sound lowered recall for most. You get *Study in silence* unless sound helped you by 18 points or more (*Study anywhere*) or by 41 or more (*Add background sound*). On real trial data this verdict repeats on a retake 88% of the time, against 47% for a plain ±10-point cut ([analysis](analysis/RESULTS.md#5-study-in-silence-or-with-sound-what-four-rounds-can-decide)). Your recall in silence sets **chunk size**. |
| **Speed** | Tap when the box turns green, 10 times. | Your median reaction time, scored against age- and sex-matched norms. |
| **Switching** | Tap 16 circles: numbers, then numbers and letters in turn. | Whether to keep **one subject per block** or **mix topics**, from how much switching slows you down compared with people your age. |
| **EEG** *(optional)* | Upload a resting recording: EDF, BDF or a Muse CSV. | Nothing about ability. You see your alpha rhythm and its percentile for your age, with the range one recording leaves open, because that is all the data supports (see below). |

## A plan you can act on

<p align="center"><img src="docs/plan.png" width="900" alt="A study plan: one subject per block, study in silence, take on whole problems, and a 56-minute next session"></p>

Each card is one decision, the number behind it, and one concrete thing to do. The most important card is marked *Start here*. The plan ends with your next session: learning blocks, recall breaks, and review days spaced over a week.

## Every number, shown

<p align="center"><img src="docs/insights.png" width="900" alt="Charts of memory round by round, reaction speed, switching cost and the EEG spectrum"></p>

Nothing is hidden behind a score. You see every memory round, every tap, both switching times and your full EEG spectrum with its alpha rhythm.

## The honest part

Ready started with a question: can a resting EEG tell you your strengths? I tested it on 299 adults from two open datasets, [MPI-LEMON](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html) in Germany and [SRM](https://openneuro.org/datasets/ds003775) in Norway, each with an eyes-closed recording and lab-measured abilities. Every number below, and the code behind it, is in [`analysis/RESULTS.md`](analysis/RESULTS.md).

| Check | Result |
|---|---|
| Alpha frequency vs. processing speed, raw | r = +0.11 in Germany, +0.08 in Norway |
| The same, once age and sex are held constant | **r = −0.04 and −0.01**; Bayes factors of 12 to 14 *for* no link, across all three abilities |
| All nine EEG measures together, predicting people the model never saw | add at most 0.003 R² over age and sex (none significant) |
| Trained in Germany, tested in Norway, and back | r between −0.03 and +0.17 for every ability |
| The strongest hint: alpha *power* | r ≈ +0.15 with every ability, but no link survives correction for the 27 pairs tested |
| Same person recorded twice (42 people) | alpha peak 0.47 Hz apart (ICC 0.75); alpha centre of gravity 0.32 Hz (ICC 0.87) |

The resting EEG mostly reflects age. Older brains have a slower alpha rhythm *and* slower test scores, which is where the raw link comes from. So Ready never infers ability from an EEG: abilities come from the tests, and the EEG is shown as what it is, a stable trait that tracks age. Ready reports the alpha rhythm's centre of gravity, the steadiest measure, with the range a single recording leaves open ("81st percentile for your age, likely 68th–89th").

## How the plan is made

```mermaid
flowchart TD
    T["Three browser tests"]:::test --> R["Fixed rules: one decision per result"]:::rule
    E["EEG recording (optional)"]:::test --> A["Alpha rhythm vs. your age"]:::rule
    R --> M["A language model writes each tip"]:::lm
    M --> C{"Passes the checks?"}:::rule
    C -- yes --> P["Your study plan"]:::out
    C -- no --> B["Built-in tip"]:::rule
    B --> P
    A --> P
    classDef test fill:#f5f3ff,stroke:#8b5cf6,color:#1d1029
    classDef rule fill:#fdf2f8,stroke:#ec4899,color:#1d1029
    classDef lm fill:#fff7ed,stroke:#f97316,color:#1d1029
    classDef out fill:#1d0a35,stroke:#1d0a35,color:#ffffff
```

1. **Fixed, auditable rules** in `server.py` make every decision, so the same results always give the same plan.
2. **A language model writes the tip** for each decision. It may not use numbers, diagnose anything, or claim the EEG explains ability. A tip that fails these checks is replaced by a built-in one.
3. **The live site** runs the same rules in your browser and uses the built-in tips, so it never needs a server.

## Fine-tuning an open model with Adaption

On the laptop version, the tips are written by **Ready v7**: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), a 4-billion-parameter open-weights model (Apache 2.0), fine-tuned with [Adaption](https://adaptionlabs.ai) and running on the laptop itself. It learned from the best of several models' answers, as picked by two reward judges. Judged blind on 256 cards from people it never saw in training, it beats the version before it under two judges from different model families. Like that version, it is close to Gemma 4 31B, a hosted model nearly eight times its size: neither judge finds a significant difference.

<p align="center"><img src="docs/eval-judging.png" width="720" alt="Blind judging against v2 on 256 held-out cards. DeepSeek V4 Flash: v7 66 wins, 153 ties, 37 losses; v6 63, 131, 62; v5 40, 129, 87. GLM 5.3 Flash: v7 108 wins, 110 ties, 38 losses."></p>

| Step | What I did |
|---|---|
| **1. Cards from real people** | `training/make_cards_v4.py` and `make_cards_v5.py` turn **310 real people** from MPI-LEMON and SRM into cards with the app's own card builder, **split by person**: 32 people are held out for 256 test cards and never appear in training. |
| **2. Many writers** | Qwen 3.8 27B, Gemma 4 31B, Qwen 3.5 397B and the previous model answer each training card (`candidates.py`). |
| **3. Verifiers and reward judges** | Rule checks (`tip_rules.py`) drop broken answers. Two reward judges, Qwen 3.8 27B and Nemotron 120B, score every tip after reading what each decision means in the app; only cards whose every tip scores 7 of 10 or more are kept, 1,029 of 2,400 (`reward_judge.py`, `select_data.py`). |
| **4. AutoScientist** | A LoRA adapter on Qwen3.5-4B (rank 32, alpha 64, learning rate 1e-4, 3 epochs), trained on the card alone so the model learns the rules instead of reading them at run time. |
| **5. On the laptop** | The adapter is merged into the base weights and saved at 8 bits (4.2 GB) for `mlx_lm.server`. If it is down or slow, the app asks Gemma on Adaption, then falls back to the built-in tips. |
| **6. Evaluation** | Every writer answers the held-out cards. Tips are checked against the rules and judged blind, in both orders, by DeepSeek V4 Flash and GLM 5.3 Flash, which are from other families than the reward judges. |

| Writer | Runs on | Passes every rule | Blind judging, wins · ties · losses | Median time |
|---|---|---|---|---|
| **Ready v7** · Qwen3.5-4B fine-tuned | Laptop | **256/256** | vs v2, 256 cards: **66 · 153 · 37** (DeepSeek), **108 · 110 · 38** (GLM)<br>vs Gemma 31B, 64 cards: 9 · 45 · 10 (DeepSeek), 13 · 31 · 20 (GLM) | **2.5 s** |
| Ready v2 · previous | Laptop | 256/256 | vs Gemma 31B: 8 · 47 · 9 (DeepSeek), 14 · 31 · 19 (GLM) | 2.7 s |
| Ready v1 · first fine-tune | Laptop | 61/64 | 6 · 48 · 10 (DeepSeek) | 5.3 s |
| Qwen3.5-4B + rules · not fine-tuned | Laptop | 47/64 | | 4.6 s |
| Gemma 4 31B + rules | Adaption | 64/64 | | 1.1 s, but 8 of 64 over the 25 s limit |

**What it took.** v2's advice repeated itself, because its single teacher copied the examples in the app's prompt. v3 and v4 explained each tip with the student's own result and lost clearly: the judges penalised reasons that overclaimed or read as beside the point. v5 switched to best-of-n data with reward judges and still lost, 40 wins to 87; the judges' reasons showed why. Its reward judges had never seen what each decision means in the app, so tips that drifted from the decision still scored 8 of 10. v6 dropped the reasons and drew level. v7 showed the reward judges the app's meaning of every decision, and won. Most of its lead comes from keeping the app's rule against number words, which v2 breaks in 41% of its tips ("one idea at a time"); where v2 kept that rule, the judges preferred v2's fuller tips or called a tie. The full write-up is in the [model card](training/MODEL_CARD.md), and the method in [training/README.md](training/README.md).

## Two ways to run it

| | Live site | Python server |
|---|---|---|
| **Runs** | In your browser, served by GitHub Pages | On your machine (FastAPI) |
| **Your data** | Never leaves your device | Goes to the server you run, and to the tip model you choose |
| **Tips** | Built-in rules | Language model with checks, built-in fallback |
| **EEG maths** | `static/local.js` | `features.py` with MNE and FOOOF |

The browser copy repeats the server's calculations exactly: the plan rules and percentiles from `server.py`, and the EEG steps from `features.py` (MNE's 1–45 Hz filter, the Welch spectrum, the FOOOF peak fit with SciPy's bounded least squares). Checked against the server on 3,000 random test results and 44 recordings, the plans were identical and so was every EEG number.

## Run it yourself

```bash
pip install -r requirements.txt
echo "ADAPTION_API_KEY=your-key" > .env   # optional; without it the built-in tips are used
uvicorn server:app --port 8000
```

Open http://localhost:8000.

- **Your own model:** set `PROFILE_BACKEND=openai`, `OPENAI_BASE_URL` and `OPENAI_MODEL` to use any OpenAI-compatible server (mlx-lm, Ollama, vLLM, LM Studio). Add `OPENAI_PROMPT=card` for a model fine-tuned on the card alone, like Ready v7 ([training/README.md](training/README.md)).
- **Browser-only copy:** `bash build_site.sh` builds `_site/`, the folder GitHub Pages serves (see `.github/workflows/pages.yml`).

## What's inside

```
server.py         FastAPI app: plan rules, norms, percentiles and the tip writer
features.py       EEG features: MNE 1–45 Hz filter, Welch spectrum, FOOOF alpha peak and centre of gravity
norms.json        age- and sex-matched norms fitted on MPI-LEMON and SRM
static/           the page, the in-browser engine (local.js) and the pitch page
training/         cards, teacher, fine-tuning, evaluation and the model card
demo_files/       two resting recordings to try
demo_truth.json   real lab percentiles for the eight sample people
build_site.sh     builds the GitHub Pages copy
```

## Built by

**Ready is a solo project by [@goolars](https://github.com/goolars)**, built at **NY HACKS 2026** in New York.

- **Asked the hard question first.** I downloaded and analysed 356 resting EEG recordings from two countries to test whether EEG can tell people their strengths. Once age is accounted for, it can't, so I built Ready on what the data does support.
- **Brought research-grade EEG analysis to the browser.** I ported MNE filtering, Welch spectra and FOOOF peak fits to JavaScript and checked them number for number against the Python reference.
- **Compared every score with real people.** Reaction time, switching cost and alpha frequency are scored against norms I fitted on two open research datasets.
- **Trained an open model that matches one nearly eight times its size.** I turned 310 real people into training and test cards split by person, distilled a 397B teacher into Qwen3.5-4B with Adaption's AutoScientist, and judged four versions blind against Gemma 4 31B. The shipped one ties it and runs on a laptop.
- **Shipped it.** A live site with 137 sign-ups, a 55-second pitch film, and this repo.

## Data and credits

- **[MPI-LEMON](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html)** (Max Planck Institute, Leipzig): resting EEG and cognitive tests behind the norms and the training cards.
- **[SRM resting-state EEG](https://openneuro.org/datasets/ds003775)** (OpenNeuro ds003775, CC0): resting EEG, the repeat recordings for the stability check, and the two recordings in `demo_files/`.
- **[Adaption](https://adaptionlabs.ai):** Adaptive Data, AutoScientist fine-tuning and hosted models: Qwen 3.5 397B (teacher), Gemma 4 31B (fallback), DeepSeek V4 Flash and GLM 5.3 Flash (judges).
- **[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache 2.0): the open model fine-tuned into Ready v7, served with [mlx-lm](https://github.com/ml-explore/mlx-lm).
- **[MNE-Python](https://github.com/mne-tools/mne-python)**, **[FOOOF](https://github.com/fooof-tools/fooof)**, SciPy and FastAPI.
- **Music in the pitch film:** Sascha Ende, ende.app (CC BY 4.0).

<p align="center"><sub>Ready is a study tool, not a medical test.</sub></p>
