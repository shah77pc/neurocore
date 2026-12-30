# Reproducing Neurocore's local learning-rule checks

I use the following synthetic-input experiment to illustrate two local behaviors of the implemented model. It does not train a classifier, load MNIST, load a checkpoint, or evaluate benchmark accuracy.

## Verified environment

- Public source commit: `fc566876dbcc2748559bdb3481f9fabfc34ab138`
- Python 3.12.16 (Linux x86-64)
- NumPy 2.5.5, Numba 0.68.1, llvmlite 0.50.0, pytest 9.2.0, Matplotlib 3.11.2
- One-thread settings used for numerical libraries
- Test result on 2026-12-30: **7 passed in 3.05 seconds** (includes JIT activity; not a speed benchmark)

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider test_core.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -m examples.synthetic_rules --out docs
```

The pinned dependency set records the environment used here. Other platforms may need compatible package versions.

## A. Paired spike timing

I initialized a 2-input, 1-excitatory-neuron circuit with a firing threshold of 1, and weights 1.05 (trigger) and 0.10 (probe). I placed the trigger at t=40 in an 80 ms stimulus, swept the probe timing from 25 ms before to 25 ms after, and called the actual `present` function with feature learning enabled. I disabled adaptive-threshold increases for this isolated test and used `nu_pre=0.01` (as in the depression unit test) instead of the default. All other parameters were default values; each of the 51 presentations produced one postsynaptic spike.

The probe weight decreased when its spike followed the postsynaptic spike, increased when it preceded it, and was unchanged for simultaneous spikes. Observed extremes were −0.00095123 and +0.02568319. The asymmetry reflects the chosen learning rates and soft weight bounds. This checks direction and timing behavior, not biological fidelity.

Data: [synthetic_stdp.csv](synthetic_stdp.csv).

## B. Lateral inhibition

I initialized 50 excitatory neurons with fixed network seed 0, and generated six 150 ms × 784 binary rasters (seeds 0–5, independent spike probability 0.05 per input per millisecond). For every inhibition setting I reused these rasters, initialized the same network weights, disabled feature learning, and measured how many excitatory neurons fired at least once.

| Inhibition strength | Mean active neurons (of 50) |
|---:|---:|
| 0 | 50.00 |
| 10 | 42.50 |
| 20 | 40.00 |
| 30 | 40.33 |
| 40 | 46.00 |

All four nonzero settings reduced mean activity relative to zero inhibition in this toy setup, but the response is nonmonotonic, and individual seeds vary. I do not infer an optimal inhibition value or a general guarantee from these six synthetic rasters.

Data: [synthetic_inhibition.csv](synthetic_inhibition.csv).

The chart is generated directly from these measurements. No external data, model weights, private logs, or raw text are required.
