"""Re-runs the seminar notebook's optimisation outside Colab and shows what it converges to.

The original objective compares the original signal with the quantised *pre-filtered* signal. There is no decoder,
so the best possible pre-filter is no filter at all, b = [1, 0, 0], and the best error is just the rounding noise.
Usage: python check_original.py MS-SNSD/clean_train/p234_002.wav
"""
import json
import random
import sys
import warnings

import numpy as np
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

nb = json.load(open("Topic_1_3_Audio_Coding_Project.ipynb"))
code = "".join(nb["cells"][0]["source"]).split("audio_file_path")[0]
code = "\n".join(l for l in code.splitlines() if not l.startswith("!") and "colab" not in l and "drive.mount" not in l)
exec(code)  # defines the notebook's functions unchanged

audio = load_audio(sys.argv[1] if len(sys.argv) > 1 else "MS-SNSD/clean_train/p234_002.wav")
random.seed(0)
np.random.seed(0)
runs = {
    "Fixed pre-filter": lambda: (fixed_coefficients, evaluate_error(apply_pre_filter(audio, fixed_coefficients), audio)),
    "Random search": lambda: random_search(audio),
    "Gradient-based": lambda: gradient_based_optimization(audio),
    "Bayesian optimisation": lambda: bayesian_optimization(audio),
    "Genetic algorithm": lambda: genetic_algorithm(audio),
}
print(f"Rounding-noise floor for a 1/128 step: {(1 / 128) ** 2 / 12:.2e}")
for name, run in runs.items():
    c, err = run()
    filtered = apply_pre_filter(audio, c)
    print(f"{name:22s} b = {np.round(c, 3)}  MSE {err:.2e}  PESQ {calculate_peaq(audio, filtered):.2f}")
