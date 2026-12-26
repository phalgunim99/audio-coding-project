# Pre-filter audio coder with black-box optimisation

**Which optimiser finds the best pre-filter for a speech coder, if you can only measure quality, not differentiate it?**

A pre-filter coder shapes the signal before quantisation and undoes the shaping after it. The quantisation noise is
then shaped too, and can be moved to where speech hides it. Perceived quality (PESQ) can't be differentiated, so the
filter has to be found by black-box optimisation. This project compares four optimisers on that problem: random
search, a gradient method with finite differences, Bayesian optimisation (TPE) and a genetic algorithm.

It started as a seminar project in the Audio Coding course at TU Ilmenau (Rilwan Salawudeen, Phalguni Mishra,
Samuel Damilola Akhibi; supervisor Muhammad Imran, Prof. Gerald Schuller). The paper, slides and original notebook are
in this repository. I later re-ran the notebook, found that its setup could not answer the question, and rebuilt the
experiment.

## What was wrong with the original version

`check_original.py` runs the original notebook's code unchanged on one speech file (the original code does not seed Optuna, so its numbers change slightly from run to run):

| Method | Coefficients found | MSE | PESQ |
|---|---|---|---|
| Fixed pre-filter | [0.5, -0.3, 0.2] | 6.1e-4 | 4.64 |
| Random search | [0.90, 0.16, -0.10] | 1.5e-5 | 4.64 |
| Gradient-based | [0.10, 0.43, 0.21] | 3.8e-4 | 4.63 |
| Bayesian optimisation | [0.94, -0.02, 0.03] | 1.0e-5 | 4.64 |
| Genetic algorithm | [0.94, 0.06, 0.02] | 6.9e-6 | 4.64 |

1. **There was no decoder.** The error compared the original signal with the quantised *pre-filtered* signal. The best
   possible pre-filter was therefore no filter, b = [1, 0, 0], and every optimiser drifts towards it. The genetic
   algorithm "won" because it got closest: its error is almost exactly the rounding noise of a 1/128 step (5.1e-6).
2. **The gradient method could not move.** Rounding makes the error flat in almost every direction, so BFGS sees a zero
   gradient and stops near its random start.
3. **The quality score could not tell the methods apart.** It was PESQ (labelled PEAQ in the notebook), computed on the
   filtered but unquantised signal, and it is 4.64 for every method, including the fixed filter.
4. **The comparison was unequal.** The genetic algorithm used up to about 1,000 evaluations, random search and Bayesian
   optimisation 50 each. There was one run per method, on one file, and the filter was tested on the file it was fitted to.

## The rebuilt experiment

```
speech -> pre-filter B(z) -> quantiser, 6 bits -> post-filter 1/B(z) -> decoded speech
```

- **Always a valid coder.** B(z) is a 4th-order FIR filter built from reflection coefficients in [-0.95, 0.95], so it
  is always minimum phase and the post-filter 1/B(z) is always stable.
- **Same bit rate for every filter.** The quantiser has 64 levels over the peak range of the pre-filtered signal:
  6 bits per sample at 16 kHz, 96 kbit/s.
- **Quality is measured after decoding.** The objective is mean wideband PESQ of the decoded speech.
  SNR is reported too.
- **Fair comparison.** Every method gets exactly 100 evaluations and runs with 5 seeds.
- **Held-out test.** Filters are optimised on 8 recordings from 4 speakers and scored once on 12 recordings from
  4 other speakers saying different sentences (MS-SNSD, from VCTK).

## Results

From `python run_experiment.py`, then `python make_report.py`. Mean ± standard deviation over 5 seeds.

| Method | Train PESQ | Test PESQ | Test SNR (dB) |
|---|---|---|---|
| No pre-filter (PCM) | 1.54 | 1.53 | 21.4 |
| Original fixed filter [0.5, -0.3, 0.2] | 1.63 | 1.65 | 22.3 |
| Pre-emphasis 1 - 0.7 z^-1 | 1.84 | 1.82 | 17.8 |
| Random search | 1.75 ± 0.07 | 1.84 ± 0.09 | 16.8 ± 4.5 |
| Gradient (L-BFGS-B, finite differences) | 1.84 ± 0.06 | 1.77 ± 0.11 | 12.5 ± 10.6 |
| **Bayesian optimisation (TPE)** | **1.88 ± 0.01** | **1.84 ± 0.01** | 17.3 ± 1.2 |
| Genetic algorithm | 1.82 ± 0.02 | 1.81 ± 0.07 | 19.1 ± 1.5 |

![Best training PESQ against the number of evaluations](results/convergence.png)

- **Bayesian optimisation is the most reliable.** It has the highest training PESQ and by far the smallest spread
  between seeds (± 0.01). It passes simple pre-emphasis after about 45 evaluations.
- **The genetic algorithm comes second** at this budget. Random search stalls after about 30 evaluations.
- **The gradient method is unreliable.** Four seeds do well, but one ends on a filter with an SNR of -6 dB.
- **All optimised filters beat plain PCM clearly** (1.53 to about 1.84 test PESQ), but **not hand-tuned pre-emphasis**
  (1.82). The best Bayesian filter is `1 - 0.51 z^-1 + 0.003 z^-2 - 0.125 z^-3 - 0.036 z^-4`, which is mostly a
  first-order pre-emphasis. The optimisers rediscover the classic solution rather than find a better one.
- **Better PESQ costs SNR.** The best-sounding filters lower the SNR by about 4 dB, because the post-filter boosts
  low-frequency noise where speech masks it. Optimising for MSE and optimising for perceived quality are different goals.
- **The training set is small.** Random search scores higher on the test speakers than on the training speakers, so
  differences of a few hundredths are within noise.

## Run it

You need git and Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./get_speech.sh                    # downloads only the 20 speech files used (MS-SNSD, MIT licence)
python run_experiment.py           # about 15 minutes on two CPU cores -> results/results.json
python make_report.py              # -> results/RESULTS.md and results/convergence.png
python check_original.py           # re-runs the original notebook's optimisation
```

For a quick test, `BUDGET=12 N_SEEDS=1 python run_experiment.py` runs in under a minute.

## Files

| File | Content |
|---|---|
| `coder.py` | Pre-filter, quantiser, post-filter, PESQ and SNR |
| `run_experiment.py` | The four optimisers, the equal budget and the train/test split |
| `make_report.py` | Results table and convergence plot |
| `check_original.py` | Runs the original notebook code and shows what it converges to |
| `Topic_1_3_Audio_Coding_Project.ipynb` | Original seminar notebook (Google Colab) |
| `Audio_Coding_Paper.pdf`, `AUDIO_CODING_SEMINAR.pdf`, `*.pptx` | Original paper, report and slides |

## Limits

- The quantiser is global per recording. Real coders adapt the filter and step size frame by frame.
- PESQ was designed for telephone-type speech quality, not for music or high-rate audio.
- 8 training and 12 test recordings are few. A larger set would separate the methods more clearly.
- Each method has default settings. Tuning the genetic algorithm or the gradient step could change the order.

## Data and licences

Speech: [MS-SNSD](https://github.com/microsoft/MS-SNSD), Reddy et al., Interspeech 2019, MIT licence; the clean speech
comes from VCTK. It is downloaded by `get_speech.sh` and is not part of this repository.
PESQ: [pesq](https://github.com/ludlows/PESQ) (ITU-T P.862).
