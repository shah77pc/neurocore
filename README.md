# Neurocore

A small spiking circuit for examining local learning rules. Neurocore uses NumPy and Numba to simulate excitatory and inhibitory leaky integrate-and-fire (LIF) neurons. Input synapses learn with trace-based spike-timing-dependent plasticity (STDP); a separate output layer learns from eligibility traces and a scalar reward prediction error.

## The circuit at a glance

```text
28 × 28 image → Poisson input → excitatory LIF cells → output LIF cells
                                    ↕                     ↑
                         paired inhibitory cells     reward-gated
                         and lateral inhibition      eligibility update
```

[`core.py`](core.py) contains the one-millisecond simulation step and the `Cortex` interface. Its three main calls serve different experiments:

| Call | Effect |
| --- | --- |
| `learn_features(image)` | Updates input-to-excitatory weights through STDP, with adaptive thresholds and synaptic scaling. |
| `learn_reward(image, label)` | Uses correctness to form a scalar reward prediction error and update the output weights. |
| `predict(image)` | Reads the output circuit without updating its weights. |

[`dendrites.py`](dendrites.py) implements a standalone nonlinear branch neuron. It is not connected to `Cortex`. Working memory, sleep replay, and global-workspace ideas in [SPEC.md](SPEC.md) are not implemented.

## Inspect the learning rules

The dataset-free [synthetic learning-rule example](examples/synthetic_rules.py) calls the model's update function and records STDP and lateral-inhibition measurements. The two-panel figure below comes from its saved CSV data; it is not a digit-classification result.

![Measured synthetic STDP weight changes and inhibition activity in two panels](docs/synthetic-learning-rules.png)

The separate [STDP robustness figure](docs/stdp-robustness.png) and [CSV](docs/stdp_robustness.csv) check the isolated pair-update equation across 792 deterministic cases: four initial probe weights, three trace constants, two depression learning rates, and 33 signed timing offsets. Every case kept the probe weight within [0, 1]. The largest absolute difference from the analytic update was about 5.25 × 10⁻¹⁷. This checks implementation consistency of that equation. See [reproducibility notes](docs/REPRODUCIBILITY.md) for commands, parameters, one-thread settings, environment, and interpretation.

To run the focused checks with the recorded dependencies, including Matplotlib used by the synthetic helper:

```sh
python -m pip install -r requirements-repro.txt
python -m pytest -q -p no:cacheprovider test_core.py test_stdp_robustness.py
python examples/synthetic_rules.py
```

The eight tests use synthetic inputs and need no dataset or network access after installation. They were verified with Python 3.12.16 on Linux x86-64. A [hosted test run](https://github.com/shah77pc/neurocore/actions/runs/52775400029) checked the test command on the branch for [CI pull request #1](https://github.com/shah77pc/neurocore/pull/1); that run does not indicate a merged workflow on `main`.

## The optional digit run

Supply `data/mnist.npz` locally with arrays `x_train`, `y_train`, `x_test`, and `y_test`: 28 × 28 grayscale images with pixel values 0–255 and labels 0–9. Obtain MNIST separately under its applicable terms.

```sh
python train.py --n_exc 400 --feat_epochs 2 --reward_epochs 2 --tag demo
python report.py logs/run_demo.jsonl
```

[`train.py`](train.py) runs unsupervised feature learning followed by reward-modulated readout training. It writes local checkpoints and JSON-lines logs; training can take time. The repository does not distribute the dataset, trained weights, raw text, or previous run logs. The feature-label assignment diagnostic uses labels to inspect the learned feature layer. It is separate from the reward-trained readout's decision.

![Archived set of 400 digit-shaped receptive fields, grouped by assigned digit](learned_fields.png)

This archived MNIST visualization shows 400 learned receptive fields grouped by the output digit above each tile. It illustrates representations rather than classification accuracy, and the current training driver does not regenerate it.

## Research boundary and references

The [broker decision research protocol](docs/TRADING_RESEARCH_PROTOCOL.md) describes a synthetic abstention example, chronological evaluation, baselines, and risk gates for future work. Neurocore contains no trading model or broker integration, and the example reports no measured trading result.

- Peter U. Diehl and Matthew Cook (2015), *Unsupervised learning of digit recognition using spike-timing-dependent plasticity*, Frontiers in Computational Neuroscience 9:99. https://doi.org/10.3389/fncom.2015.00099
- MNIST Database of Handwritten Digits, Yann LeCun, Corinna Cortes and Christopher J. C. Burges. http://yann.lecun.com/exdb/mnist/
