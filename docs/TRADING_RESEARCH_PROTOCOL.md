# Neural decision research for broker workflows

**Status:** research protocol and synthetic example. Neurocore does not currently contain a broker integration, market-data pipeline, trained trading model, or verified trading result. This document defines a testable path; it is not a performance claim or investment recommendation.

## Research question

Can a stateful, neuron-inspired model produce a *measurably better calibrated* short-horizon trade signal than simple, properly tuned baselines after realistic costs, while staying within explicit risk controls? Prediction quality, trade utility, and operational safety are separate outcomes.

## Proposed boundary

```text
timestamped bars -> causal features -> model state -> calibrated forecast
                                                -> decision policy -> risk gate
                                                -> paper order intent -> simulated fills
```

The model should emit a forecast and uncertainty estimate, never a broker order. A separate, deterministic risk gate may reject or reduce an intent. A future broker adapter, if ever built, must consume only validated orders after paper testing. This repository provides none of those trading components today.

## Minimal synthetic decision trace

The following numbers are invented to make the contract inspectable, not observed market data or a Neurocore output.

| Field | Example | Meaning |
| --- | ---: | --- |
| Observation time | 10:00:00 UTC | Last fully closed bar |
| Midprice | 100.00 | Fictional quote |
| Forecast horizon | 5 minutes | Fixed before evaluation |
| Calibrated probability of positive *net* return | 0.57 | Hypothetical model output |
| Expected gross move | 0.18% | Hypothetical estimate |
| Round-trip spread, fees, slippage | 0.12% | Cost assumption |
| Expected net move | 0.06% | 0.18% minus 0.12% |
| Minimum required edge | 0.10% | Policy threshold |
| Decision | abstain | Net edge is below threshold |

This trace demonstrates abstention even when the directional probability is above 0.5. In an implementation, record the raw input time, feature version, model version, calibration version, all cost assumptions, proposed intent, each gate outcome, and simulated fill. Never infer a fill or profit from a forecast alone.

## Evaluation design

1. **Data contract.** Define instrument, venue, quote convention, bar construction, timezone, missing-bar policy, corporate actions where applicable, and permissible source/license. Preserve source timestamps and receipt timestamps. Use only information available at the decision instant. Keep account data and credentials out of public fixtures.
2. **Targets.** Before seeing test results, define the horizon and whether the label is midprice direction, executable net return, or a risk-adjusted outcome. Avoid ambiguous "winning trade" labels. Account for spread, commission, financing where relevant, slippage, rejected orders, and latency.
3. **Splits.** Use chronological training, validation, and untouched test periods. Purge overlapping label horizons and add an embargo at split boundaries. Fit normalization, feature selection, calibration, and thresholds only on earlier data. Record every research iteration on the validation period; do not silently reuse the test period.
4. **Comparators.** Include no-trade, fixed-rule momentum/mean-reversion, logistic regression on identical causal features, and a simple non-spiking neural model with comparable input and tuning budgets. The proposed spiking model must earn its complexity against these baselines.
5. **Neural ablations.** Remove plasticity, recurrent state, adaptive thresholds, and any reward-modulated readout one at a time. Compare with shuffled labels and time-shifted features as leakage checks. Keep random seeds, parameter counts, training budget, and data access comparable.
6. **Calibration and policy.** Evaluate probability calibration before translating forecasts into trade intents. Set thresholds and position sizing on validation data only. Report coverage and outcomes of abstentions separately.
7. **Paper execution.** Replay decisions in event time with a broker-like simulator: quote age checks, market hours, minimum lot sizes, order rejection, partial fills, spread, fees, and a conservative slippage model. Log equity and exposure after every event. A simple bar-close backtest is not evidence of executable performance.
8. **Risk gate.** Independently enforce maximum per-trade exposure, portfolio exposure, daily loss, stale-data age, duplicate intent, and a kill switch. Test that invalid or missing forecast fields result in abstention. Do not let the model override the gate.
9. **Reporting.** Publish sample count, time periods, cost assumptions, net return, drawdown, turnover, exposure, calibration error, precision/recall at the chosen policy, and uncertainty intervals computed by a time-aware method. Show per-regime and stress-period slices. Report negative results and sensitivity to costs.

## Progression gates

- **Protocol complete:** feature and target definitions, split calendar, cost model, risk rules, and baselines are frozen in a versioned document.
- **Offline experiment:** deterministic data preparation and replay reproduce a result from a clean checkout; all reported figures identify dataset provenance and evaluation period.
- **Paper broker:** a separately reviewed adapter runs with non-funded credentials, order limits, reconciliation, and failure-mode tests. This is future work, not part of Neurocore.
- **Live consideration:** requires independent operational, security, and regulatory review. No live-trading readiness follows from an offline score.

## Small first implementation, if pursued later

Use a tiny, licensed or wholly synthetic time series; implement a causal feature builder, chronological splitter, no-trade and logistic baselines, and a report that records every abstention and cost assumption. Do not add an exchange SDK at this stage. Only then evaluate whether Neurocore's existing LIF/STDP components can be adapted to the same input/output contract. The present Neurocore tests demonstrate component behavior on synthetic inputs, not forecasting or trading skill.

## Relationship to existing projects

Neurocore explores local plasticity and neuron dynamics. [GENESIS](https://github.com/shah77pc/genesis-neural-components) contains other spiking research components. Older trading repositories such as [FXBot](https://github.com/shah77pc/FXBot) and [Tensorflow-IQ-option-trading](https://github.com/shah77pc/Tensorflow-IQ-option-trading) concern trading and model code; their results and broker behavior are not inherited here. The distinct contribution of this protocol is a falsifiable bridge from a neural forecast to a gated, cost-aware, auditable paper decision.
