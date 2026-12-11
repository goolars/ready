<p align="center">
  <a href="https://goolars.github.io/ready/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.png">
      <img src="docs/hero-light.png" alt="Ready. How do you study best? Three short browser tests and an optional EEG recording become a study plan built on your own results." width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://goolars.github.io/ready/"><img src="docs/btn-try.png" height="48" alt="Try Ready live"></a>
  &nbsp;
  <a href="https://goolars.github.io/ready/pitch/"><img src="docs/btn-pitch.png" height="48" alt="Watch the 55-second pitch"></a>
</p>

<p align="center">
  <b>310</b> people analysed &nbsp;·&nbsp; <b>2</b> countries &nbsp;·&nbsp; <b>3</b> browser tests &nbsp;·&nbsp; <b>1,208</b> training cards &nbsp;·&nbsp; <b>0</b> sign-ups
</p>

<p align="center">
  <a href="https://goolars.github.io/ready/pitch/"><img src="docs/demo.gif" width="820" alt="Ready in action: the landing page, an EEG upload, the memory test with sound, the switching test and the finished study plan"></a>
  <br>
  <sub>Highlights from the pitch. <a href="https://goolars.github.io/ready/pitch/">Watch all 55 seconds with sound</a>.</sub>
</p>

Ready turns about three minutes of browser tests into a study plan built on your own numbers: where to study, how big to make each chunk, and whether to mix subjects. Add a resting EEG recording and you also see your alpha rhythm, compared with people your age.

The live site runs entirely in your browser. Nothing to install, no account, and your recordings and results never leave your device.

## Three tests, about three minutes

<p align="center"><img src="docs/tests.png" width="900" alt="The EEG upload, speed, memory and switching screens"></p>

| Test | What you do | What it decides |
|---|---|---|
| **Memory, with and without sound** | Recall 7 digits in order, 8 rounds. Half the rounds play background sound. | **Where** you study. Recall 10 or more points lower with sound gives *Study in silence*; 10 or more points higher gives *Add background sound*. Your recall in silence sets **chunk size**. |
| **Speed** | Tap when the box turns green, 10 times. | Your median reaction time, scored against age- and sex-matched norms. |
| **Switching** | Tap 16 circles: numbers, then numbers and letters in turn. | Whether to keep **one subject per block** or **mix topics**, from how much switching slows you down compared with people your age. |
| **EEG** *(optional)* | Upload a resting recording: EDF, BDF or a Muse CSV. | Nothing about ability. You see your alpha peak and percentile for your age, because that is all the data supports (see below). |

## A plan you can act on

<p align="center"><img src="docs/plan.png" width="900" alt="A study plan: one subject per block, study in silence, take on whole problems, and a 56-minute next session"></p>

Each card is one decision, the number behind it, and one concrete thing to do. The most important card is marked *Start here*. The plan ends with your next session: learning blocks, recall breaks, and review days spaced over a week.

## Every number, shown

<p align="center"><img src="docs/insights.png" width="900" alt="Charts of memory round by round, reaction speed, switching cost and the EEG spectrum"></p>

Nothing is hidden behind a score. You see every memory round, every tap, both switching times and your full EEG spectrum with its alpha peak.

## The honest part

Ready started with a question: can a resting EEG tell you your strengths? I tested it on 310 people from two open datasets, [MPI-LEMON](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html) in Germany and [SRM](https://openneuro.org/datasets/ds003775) in Norway: 356 recordings, about 10 GB.

| Check | Result |
|---|---|
| Alpha peak vs. processing speed, raw | r = +0.18 in Germany, +0.09 in Norway |
| The same, once age is taken into account | **r = 0.01 in both** |
| Young people only / older people only | r = +0.06 / −0.09 |
| Five EEG measures combined, trained in Germany, tested in Norway | r between 0 and 0.13 for every ability |
| Alpha peak, same person recorded twice (42 people) | r = 0.74, about 0.46 Hz apart |

The resting EEG mostly reflects age. Older brains have a slower alpha rhythm *and* slower test scores, which is where the raw link comes from. So Ready never infers ability from an EEG: abilities come from the tests, the EEG is shown as what it is (a stable trait that tracks age), and every plan decision is tied to a number you produced.

## How the plan is made

```mermaid
flowchart TD
    T["Three browser tests"]:::test --> R["Fixed rules: one decision per result"]:::rule
    E["EEG recording (optional)"]:::test --> A["Alpha peak vs. your age"]:::rule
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

To get a small open model that follows these rules, I built the training data from real people and used [Adaption](https://adaptionlabs.ai) to fine-tune it.

| Step | What I did |
|---|---|
| **1. Training cards** | `training/make_cards_v3.py` turns **302 real people** from MPI-LEMON and SRM (the 8 sample people held out) into **1,208 cards**. It uses the app's own card builder, so the model trains on exactly what the app sends it. Percentiles come from each person's real age-adjusted scores, with small noise for the browser-test versions. |
| **2. Adaptive Data** | The cards went to Adaption as prompts only. Adaption wrote the tips for every card following my rulebook, graded each row against it and removed duplicates: dataset `study_plan_tips_by_profile`, 1,208 rows. |
| **3. AutoScientist** | Fine-tuning of the open-weights **[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache 2.0): instruction tuning with a LoRA adapter, starting from Adaption's recommended settings (rank 16, alpha 32, learning rate 5e-5), up to 2 rounds, with a 70% target win rate. |
| **4. Serving** | The server talks to any OpenAI-compatible endpoint, so the trained adapter plugs in with `PROFILE_BACKEND=openai`. Until then, Adaption's hosted Gemma 4 31B writes the tips, under the same rules and checks. |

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

- **Your own model:** set `PROFILE_BACKEND=openai`, `OPENAI_BASE_URL` and `OPENAI_MODEL` to use any OpenAI-compatible server (Ollama, vLLM, LM Studio).
- **Browser-only copy:** `bash build_site.sh` builds `_site/`, the folder GitHub Pages serves (see `.github/workflows/pages.yml`).

## What's inside

```
server.py         FastAPI app: plan rules, norms, percentiles and the tip writer
features.py       EEG features: MNE 1–45 Hz filter, Welch spectrum, FOOOF alpha peak
norms.json        age- and sex-matched norms fitted on MPI-LEMON and SRM
static/           the page, the in-browser engine (local.js) and the pitch page
training/         the training-card builder and the 1,208 cards
demo_files/       two resting recordings to try
demo_truth.json   real lab percentiles for the eight sample people
build_site.sh     builds the GitHub Pages copy
```

## Built by

**Ready is a solo project by [@goolars](https://github.com/goolars)**, built at **NY HACKS 2026** in New York.

- **Asked the hard question first.** I downloaded and analysed 356 resting EEG recordings from two countries to test whether EEG can tell people their strengths. Once age is accounted for, it can't, so I built Ready on what the data does support.
- **Brought research-grade EEG analysis to the browser.** I ported MNE filtering, Welch spectra and FOOOF peak fits to JavaScript and checked them number for number against the Python reference.
- **Compared every score with real people.** Reaction time, switching cost and alpha frequency are scored against norms I fitted on two open research datasets.
- **Trained an open model on real data.** I turned 302 real people into 1,208 training cards, refined them with Adaption's Adaptive Data and launched a LoRA fine-tune of Qwen3.5-4B with AutoScientist.
- **Shipped it.** A live site anyone can use without signing up, a 55-second pitch film, and this repo.

## Data and credits

- **[MPI-LEMON](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html)** (Max Planck Institute, Leipzig): resting EEG and cognitive tests behind the norms and the training cards.
- **[SRM resting-state EEG](https://openneuro.org/datasets/ds003775)** (OpenNeuro ds003775, CC0): resting EEG, the repeat recordings for the stability check, and the two recordings in `demo_files/`.
- **[Adaption](https://adaptionlabs.ai):** Adaptive Data, AutoScientist fine-tuning and hosted inference.
- **[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache 2.0): the open model being fine-tuned.
- **[MNE-Python](https://github.com/mne-tools/mne-python)**, **[FOOOF](https://github.com/fooof-tools/fooof)**, SciPy and FastAPI.
- **Music in the pitch film:** Sascha Ende, ende.app (CC BY 4.0).

<p align="center"><sub>Ready is a study tool, not a medical test.</sub></p>
