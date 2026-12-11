# Autofit's inner agent on a self-hosted model: one clean run

This is the inner modelling agent, not only the steering layer. In session 73c126, Autofit's
experiment loop ran on `qwen3.8-27b`, a self-hosted model behind an Anthropic-compatible gateway
(HTW KI-Werkstatt vLLM). Claude was not in the loop. The earlier Track B work (B2_REPORT.md, part 2)
ported only the steering layer; this run ports the agent itself.

## What had to change

Branch `qwen-inner-agent` in this fork, commit `2d49554`:

- `src/autofit/core/agent.py`: `AUTOFIT_OPEN_AGENT_MODEL` names one self-hosted model the loop
  may run on. Unset, the loop accepts only the two Claude models, as before. A self-hosted model
  has no per-token price here, so its spend estimate is zero.
- `tools/qwen_anthropic_shim.py`: the gateway rejects Claude Code's request order
  (`400 System message must be at the beginning`). The shim moves every system text to the top of the
  request, folds any non-user, non-assistant message into the first user turn, and logs request
  shapes only, never contents or keys.
- Tests: two new cases in `tests/core/test_agent.py`. The full suite passes (1,220 tests).

Without the shim, Claude Code's first request fails with that 400. With it, a one-call probe
returns `OK`, and the session's agent requests return status 200.

## The run

| | Clean Qwen run (73c126) | Claude run (338825) |
|---|---|---|
| Agent | `claude -p` on qwen3.8-27b via shim | Claude (model not recorded here) |
| Data | OpenML Adult, 48,842 rows | not recorded here |
| Backend | remote TabPFN via autofit-serve on HTW | not recorded here |
| Budget | 8 experiments (3 setup, 5 agent) | not recorded here |
| Metric | ROC AUC, 8-fold CV | ROC AUC (fold count not recorded here) |
| Report text | template (`--report-model none`) | not recorded here |

Scores (cross-validated ROC AUC):

| | Baseline | Best single | Ensemble |
|---|---|---|---|
| Qwen, 73c126 | 0.9342 | 0.9342 (baseline; nothing beat it) | 0.9343 (+0.01%) |
| Claude, 338825 | 0.9342 | 0.9343 (007 no_sign_flip) | 0.9343 |

## What the Qwen agent tried

From its closing message and the session log:

| Experiment | Single ROC AUC | Δ vs baseline |
|---|---|---|
| baseline | 0.93421 | — |
| capital_feats (log1p and indicators for gain, loss, fnlwgt) | 0.93419 | −0.00002 |
| no_signflip (random sign flip off on all four pipelines) | 0.93414 | −0.00007 |
| nosign_caplog (both combined) | 0.93399 | −0.00022 |
| drop_fnlwgt | 0.93386 | −0.00035 |
| poly_features (all polynomial features) | 0.93260 | −0.00161 |

Final ensemble: baseline, no_signflip, capital_feats and portfolio_autocat, 0.93427 in the agent's
own figures.

## Reading the comparison

- The two sessions reach the same result to four decimals. Neither agent found a single change that
  beats TabPFN's defaults on this table. The gains are in the ensemble, within 0.0001.
- The differences between experiments are at the level of the run-to-run noise the agent measured
  on a different dataset (Kaggle S6E12, about 0.00025 between near-identical setups), so this is
  one run per agent, not a ranking of the two agents.
- The Qwen agent's closing message says it ran five experiments. The session log shows eight
  scored runs (three setup, five agent). The summary is correct about the five agent runs, and
  it omits the setup runs.
- Both baselines are 0.9342 and both ensembles are 0.9343. That agreement is the useful signal
  here, not the 0.0001 gap.

## Caveats

- One run per agent, one dataset. No repeat with another seed.
- The Claude session 338825 ran before the shim existed. Its session record is no longer in the
  local session store, so its agent model, data, budget and settings can't be checked here. Its
  scores are the only figures this comparison uses.
- Cost: the agent ran on the university's free vLLM, so the Claude LLM cost is zero. The TabPFN
  work ran on our HTW GPU job, with no TabPFN API tokens.

## Reproduce

```bash
cd autofit && git checkout qwen-inner-agent
export LITELLM_API_KEY=...                         # from the HTW gateway setup
python tools/qwen_anthropic_shim.py --port 8787 &
eval "$(autofit-cluster env <serve-job-name>)"     # a running autofit-serve on HTW
export AUTOFIT_OPEN_AGENT_MODEL=qwen3.8-27b ANTHROPIC_BASE_URL=http://127.0.0.1:8787 ANTHROPIC_AUTH_TOKEN=unused
autofit start data/adult/adult.csv --target class --model qwen3.8-27b \
    --max-iterations 8 --report-model none --metric roc_auc
```
