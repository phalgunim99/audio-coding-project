# Results

6 bits per sample at 16 kHz (96 kbit/s), pre-filter order 4, 100 evaluations per run, 5 seeds per method (mean ± standard deviation).

Optimised on 8 recordings from 4 speakers; tested on 12 recordings from 4 other speakers saying different sentences.

| Method | Train PESQ | Test PESQ | Test SNR (dB) |
|---|---|---|---|
| No pre-filter (PCM) | 1.54 | 1.53 | 21.4 |
| Original fixed filter [0.5, -0.3, 0.2] | 1.63 | 1.65 | 22.3 |
| Pre-emphasis 1 - 0.7 z^-1 | 1.84 | 1.82 | 17.8 |
| Random search | 1.75 ± 0.07 | 1.84 ± 0.09 | 16.8 ± 4.5 |
| Gradient (L-BFGS-B, finite differences) | 1.84 ± 0.06 | 1.77 ± 0.11 | 12.5 ± 10.6 |
| Bayesian optimisation (TPE) | 1.88 ± 0.01 | 1.84 ± 0.01 | 17.3 ± 1.2 |
| Genetic algorithm | 1.82 ± 0.02 | 1.81 ± 0.07 | 19.1 ± 1.5 |

Best filter of the method with the highest mean training PESQ (Bayesian optimisation (TPE), seed 2, test PESQ 1.83): `B(z) = 1.000 -0.509z^-1 +0.003z^-2 -0.125z^-3 -0.036z^-4`

![Best training PESQ against the number of evaluations](convergence.png)
