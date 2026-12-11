# Ready

Three short browser tests and an optional EEG recording become a study plan with clear actions.

**[Try it live](https://goolars.github.io/ready/)** · **[Watch the 55-second demo](https://claude.ai/artifact/5RYhWdf22WBNHhuWAy9RcF)**

[![Ready demo video](docs/demo_poster.jpg)](https://claude.ai/artifact/5RYhWdf22WBNHhuWAy9RcF)

The live site runs entirely in your browser, so your recordings and results never leave your device. Its tips come from the built-in rules. The version where a language model writes the tips runs from our laptop while it is on: [Ready with AI tips](https://tokyo-analyses-calcium-giant.trycloudflare.com). To run it yourself, see [Run](#run).

- **Memory, with and without sound:** 8 rounds of 7 digits. Half the rounds play background sound, so you see whether sound costs you recall. This decides *where* you study.
- **Speed:** a 10-trial reaction test, scored against age- and sex-matched norms.
- **Switching:** a two-part trail test (numbers, then numbers and letters). It decides whether you should study one subject per block or mix topics.
- **EEG (optional):** upload an EDF/BDF file or a Muse CSV. You get your alpha-rhythm spectrum and peak frequency, compared with people your age.

## The honest part

We tested whether resting EEG predicts cognitive ability in 310 people from two open datasets (MPI-LEMON in Germany and SRM in Norway). Once age is taken into account, it does not: every correlation is close to 0. So Ready never infers ability from EEG. Capabilities come from tests, the EEG is shown as what it is (a stable trait that tracks age), and every plan decision is tied to a number you produced.

## How the plan is made

1. Fixed, auditable rules on your results make each decision. For example, 10 or more points lower recall with sound leads to "Study in silence".
2. A language model writes the concrete tip for each decision. It may not use numbers, diagnose anything, or claim the EEG explains ability. Any tip that fails these checks is replaced by a built-in one.
3. The model is being fine-tuned on Adaption. `training/` holds the 1,208 training cards, built from the 302 real people (demo people held out) in exactly the app's input format.

## Run

```bash
pip install -r requirements.txt
echo "ADAPTION_API_KEY=your-key" > .env   # optional; without it the built-in tips are used
uvicorn server:app --port 8000
```

Open http://localhost:8000.

Browser-only copy: `bash build_site.sh` builds `_site/`, the folder GitHub Pages serves (see `.github/workflows/pages.yml`). There, `static/local.js` repeats the server's calculations: the plan rules and percentiles from `server.py`, and the EEG steps from `features.py` (MNE's 1–45 Hz filter, the Welch spectrum, the FOOOF peak fit with scipy's bounded least squares). We checked it against the server on 3,000 random test results and 44 recordings. The plans were identical, and so was every EEG number.

To use the fine-tuned model from any OpenAI-compatible server (Ollama, vLLM, LM Studio), set `PROFILE_BACKEND=openai`, `OPENAI_BASE_URL` and `OPENAI_MODEL`.

## Data

- **Norms:** reaction time, trail-test ratio and alpha frequency, fitted on MPI-LEMON and SRM (`norms.json`).
- **Sample recordings:** `demo_files/` contains two resting recordings from the SRM dataset (OpenNeuro ds003775, CC0).

Ready is a study tool, not a medical test.
