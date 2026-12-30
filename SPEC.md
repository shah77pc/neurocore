# neurocore: corrected spec

What changed from the original 9-layer spec, and what's built.

| Layer | Original claim | Fix | Status |
|---|---|---|---|
| 1 Hardware | memristors, 3D stacking, Loihi 2 | Irrelevant to a software model. Dropped. | n/a |
| 2 LIF | `V(t+1) = βV(t) + W·X(t) − V_th·S(t)` | Correct. Added refractory period and a voltage floor (inhibitory reversal). | `core.py` |
| 3 STDP | pair rule, A+/A−, τ+/τ− | Correct sign convention, but alone it runs away. Added soft bounds, **synaptic scaling** (per-neuron weight sum fixed), **adaptive thresholds**. | `core.py` |
| — Inhibition | *missing* | Explicit I population, 1:1 driven by E, inhibits every other E → winner-take-all. Without it every neuron learns the same thing. | `core.py` |
| 4 Dendrites | `g(Σ W·X)·d_k` | That's a point neuron times a gain. Correct form: `soma = Σ_k σ_k(Σ_{i∈B_k} W_i x_i)`, a nonlinearity per branch before the sum. | `dendrites.py` (standalone) |
| 5 Oscillations | gamma binds, theta consolidates | Theta = hippocampal encoding and sequences. Consolidation = sleep slow waves + sharp-wave ripples. Binding-by-synchrony is disputed. | not built |
| 6 Neuromodulation | `W_eff = W·(1+α·DA)·(1+γ·ACh)` | **DA gates plasticity, not transmission:** `ΔW = η · DA · eligibility`, `DA = r − r̄` (reward prediction error). ACh = input gain (re-presents a stimulus louder when the cortex stays silent). NE = exploration noise in the output layer. 5-HT needs a delayed-reward task first. | `core.py` (DA, ACh, NE) |
| 7 Memory | WM loops, facilitation, STDP + sleep, hippocampal index | Plausible as listed. | not built |
| 8 Columns | L4 → L2/3 → L5 → L6 ↔ thalamus | Flow is right. "Each column = a pattern micro-processor" is a hypothesis. | not built |
| 9 Global workspace | "this is where it gets alive" | It's a broadcast/routing mechanism, not a consciousness switch. | not built |

## Built circuit
```
Poisson input (784) --STDP--> E (LIF + adaptive θ) <--inhibition-- I (LIF, 1:1 from E)
E --reward-modulated STDP (eligibility × DA)--> 10 output LIF (mutual inhibition, NE noise)
```
No backprop, no labels in the decision path. Labels only produce a scalar reward (correct or not).
The "assign" accuracy in logs is a Diehl & Cook-style diagnostic of feature quality, not the model's answer.

## Order to add the rest
1. Dendritic branches inside E neurons (does clustering improve features?)
2. Recurrent working memory loop + short-term facilitation (needs a delay task)
3. Hippocampal index + sleep replay (needs a continual-learning task: does replay stop forgetting?)
4. Thalamic gating / workspace (needs a multi-column task)

Each step gets a metric before the next one starts.

## Run
```
python -m pytest -q test_core.py
python train.py --n_exc 400 --feat_epochs 2 --reward_epochs 2 --tag NAME
python report.py logs/run_NAME.jsonl
```
