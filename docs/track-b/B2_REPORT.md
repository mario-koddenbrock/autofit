# B2 report: Autofit outside Claude Code

Track B entry for the Prior-elves challenge (see `CHALLENGE.md`). Two independent ports, both
tested end to end:

1. **The TabPFN model backend** — from the TabPFN API to open-weights models, locally or on a
   cluster GPU server (SLURM or Kubernetes). Fork branch `local-backends`
   (`mario-koddenbrock/autofit`), upstream issue #6, PR #7 (draft).
2. **The agent layer** — the whole competition run (sessions, steering, predicts, submissions)
   orchestrated by a non-Claude agent: OpenCode running a self-hosted Qwen3 27B via the
   university's vLLM, instead of Claude Code.

Honest scope: Autofit's inner modelling agent is a Claude Code plugin. In Parts 1 and 2 it still
ran on Claude. Part 3 runs it on a self-hosted model. What moved off Claude is (a) where the
models compute, (b) who drives the machine (the understanding-of-the-data and steering layer),
and (c) in Part 3, the inner agent itself.

## Part 1: model backends (`AUTOFIT_BACKEND`)

`api` (default, unchanged) | `local` | `remote` — selected for the whole process by one
environment variable:

- `local`: open-weights TabPFN (`tabpfn` package, `AUTOFIT_LOCAL_MODEL`, default `v3.5`) on
  this machine's CUDA / Apple MPS / CPU.
- `remote`: the same model on a GPU node running `autofit-serve`; stateless fit+predict per
  call, numeric arrays as `.npz` (no pickle), shared secret `AUTOFIT_REMOTE_TOKEN` over
  `AUTOFIT_REMOTE_URL`. The server decides the model version.
- The API's token checks, token budget and server-side CV apply to `api` only.

New modules: `src/autofit/backend.py` (selection), `serve.py` (the server), `cluster.py`
(`autofit-cluster` launcher); deploy examples in `deploy/` (SLURM sbatch, Kubernetes Job +
Service, Dockerfile). 1191 tests pass, 10 new, fakes only (no torch in CI).

### Evidence: full sessions on cluster GPUs

- **HTW SLURM (A100), session 338825** — `autofit-serve` as SLURM job 239065, SSH tunnel from
  the laptop, `AUTOFIT_BACKEND=remote`. OpenML Adult (48,842 rows, 8 folds, budget 8): baseline
  TabPFN-3.5 ROC AUC 0.9342, best experiment `007 no_sign_flip` 0.9343, ensemble 0.9343.
  `autofit predict` on new rows went through the server. ~7.5 s/fold, 70–85 s/experiment; the
  job was cancelled afterwards.
- **Kubernetes (H200), session aba2ba** — same workflow, 5 experiments: baseline 0.93422,
  ensemble 0.93428, plus `autofit predict`. This run found a server memory leak (+0.85 GiB per
  request, per-request threads); the fix (one worker thread per model) was verified on-cluster
  (30 requests, 2.8 GiB flat). `autofit-cluster connect` and `--stop-after` verified on the
  cluster.

### What had to change (the rubric asks)

- Wire format: `.npz` float arrays instead of pickled objects, so the server accepts any client.
- Auth: bearer token, checked before the model loads; the server refuses to start without a GPU
  model it can name.
- Threading: one worker thread per model (the leak fix above).
- Lifecycle: `autofit-serve --port 0` (ephemeral port discovery) and `--stop-after` so the
  Kubernetes Job is self-terminating; the launcher adds `activeDeadlineSeconds` as a hard stop.
- Cluster glue: conda activation before `set -u` in the sbatch script; `connect` to re-attach
  after a queued job or a dropped tunnel.
- Upstream hygiene: 13 Bugbot findings fixed in two review rounds; PR left as draft with
  reproducible tests for the maintainer.

## Part 2: a non-Claude agent driving Autofit end to end

The Track A run (`A1_REPORT.md`, S6E12, LB 0.83896, rank ~67/1,095) was not steered from
Claude Code. It was steered from an OpenCode session whose model is a **self-hosted Qwen3 27B
served by the university's vLLM** (free, HTW GPU, via a LiteLLM provider). The orchestration
layer had no Anthropic key; the inner Autofit agent still ran on Claude in these sessions.

What the non-Claude agent did, all through the public CLI:

- started both Autofit sessions (`b18d4b` without notes, `1bcb7b` with three steering notes)
  and kept identical setup between them;
- injected the steering notes with `autofit steer`, waited with `autofit wait --timeout`,
  read state with `autofit status --json`;
- mapped each note to the experiments it changed (ratio features → best single model 029 in the
  final ensemble; synthetic-data artifacts → 023/037 in the ensemble; class-balance note →
  correctly rejected);
- generated the test predictions with `autofit predict`;
- built the post-Autofit stack phase (rank blends with the community OOF-bank finals), verified
  every file, and drove all 20+ leaderboard submissions, including the overnight SLURM submit
  job on HTW.

Why it matters: the steering layer is where the human-in-the-loop value of Autofit lives ("you
bring the understanding of the data"). It now runs on a free self-hosted model instead of a
paid LLM API. Part 1 shows the TabPFN side can run on open weights. Part 3 runs the inner agent
on the same kind of model.

## Part 3: the inner agent on a self-hosted model

`AUTOFIT_OPEN_AGENT_MODEL` runs Autofit's agent loop on qwen3.8-27b (HTW vLLM), reached through an
Anthropic-compatible shim (`tools/qwen_anthropic_shim.py`). The shim reorders messages, because the
HTW gateway rejects a system message that is not first. The full Autofit test suite passes
(1,220 tests).

Two complete sessions on OpenML Adult (48,842 rows, budget 8, ROC AUC, 8 of 8 experiments):

- **73c126**: TabPFN backend remote (`autofit-serve` on HTW, job 239482) and inner agent
  qwen3.8-27b. Final ensemble of 4 experiments, 0.9343 against a baseline of 0.9342. This is the
  first run with both changes at once.
- **9357e8**: final ensemble of 3 experiments, 0.9343 against a baseline of 0.9342.

The Claude reference run is session 338825 (HTW A100, same data and budget): ensemble 0.9343.
The two runs match on this dataset. The data does not show whether the open-weights agent is
better or worse at steering.

## Session reports

- `reports/autofit-report-73c126.html` — inner agent on Qwen, remote backend (Adult).
- `reports/autofit-report-9357e8.html` — inner agent on Qwen (Adult).
- `reports/autofit-report-338825.html` — the HTW A100 remote session (Adult).
- `reports/autofit-report-aba2ba.html` — the Kubernetes session (Adult).
- `reports/autofit-report-{b18d4b,1bcb7b}.html` — the two S6E12 sessions driven
  by the OpenCode/Qwen agent (Track A).

## How to run

See the fork's `deploy/README.md` for the full options. Short form:

```bash
# 1. serve a model on a cluster GPU (SLURM example; kubernetes equivalent in the README)
autofit-cluster up slurm --ssh hpc --partition gpu --time 4:00:00 \
    --setup 'eval "$(conda shell.bash hook)"' --setup 'conda activate autofit-serve'
eval "$(autofit-cluster env)"          # sets AUTOFIT_BACKEND=remote + URL + token

# 2. run Autofit exactly as usual (plugin, CLI or Python)
autofit start                          # or: run it from any agent that can call the CLI

autofit-cluster status                 # 3. watch it
autofit-cluster down                   # 4. tear the server down
```

`AUTOFIT_BACKEND=local` needs only the `tabpfn` package next to Autofit and any CUDA/MPS/CPU
machine — no cluster at all.

## Cost

- Adult sessions (Part 1): cluster GPU time only — open-weights models, no TabPFN tokens.
- S6E12 (Part 2): the steering/orchestration layer ran entirely on free vLLM inference
  (university); the two inner Autofit sessions used the usual TabPFN API (81.5M tokens,
  ~$5.62 of Claude usage for the inner agent).
