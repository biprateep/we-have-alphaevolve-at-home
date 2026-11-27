# `local-alphaevolve` Benchmark Suite

Reproducible evolutionary code-discovery benchmarks spanning geometry, analysis,
combinatorics, black-box optimization, systems load balancing, and GPU kernels —
designed for low-budget, high-intelligence CLI runs (10–300 iterations) on local
CPUs and GPUs (including NVIDIA DGX Spark GB10).

> **Quickstart examples:** For ultra-fast (<0.1s) starter tasks, see also
> `examples/bin_packing` and `examples/circle_packing` (`n=16`).

## Benchmark Catalog

All 8 CPU benchmarks require only `numpy` and run in `<0.3s` per evaluation.
The GPU kernel benchmark (`triton_fused_rmsnorm_swiglu`) runs in a user-supplied
PyTorch/Triton CUDA environment via `evaluator.python_bin` and falls back
gracefully on CPU-only machines.

| Benchmark | Tier | Deps | Eval Time | Seed Baseline | Mock (2 iters) | Known Strong / SOTA |
|---|---|---|---:|---:|---:|---:|
| [`multimodal_optimization`](multimodal_optimization/) | Tier 1 (Smoke / Opt) | `numpy` | ~0.20s | `-2.38585` | `+0.06904` | `> 0.0` (hybrid DE + polish) |
| [`moe_expert_placement`](moe_expert_placement/) | Tier 1/3 (Systems / ADRS) | `numpy` | ~0.07s | `0.40009` | `0.99353` | `~0.995+` (EPLB + swaps) |
| [`circle_packing_26`](circle_packing_26/) | Tier 2 (Geometry) | `numpy` | ~0.05s | `2.08622` | `2.47420` | `2.63586` (AlphaEvolve) |
| [`heilbronn_triangle_11`](heilbronn_triangle_11/) | Tier 2 (Geometry) | `numpy` | ~0.08s | `0.00879` | `0.02198` | `0.03653` (AlphaEvolve) |
| [`max_min_ratio_16`](max_min_ratio_16/) | Tier 2 (Geometry) | `numpy` | ~0.07s | `-18.00000` | `-14.29405` | `-12.88927` (AlphaEvolve) |
| [`first_autocorrelation`](first_autocorrelation/) | Tier 2 (Analysis) | `numpy` | ~0.02s | `-2.00000` | `-1.64993` | `-1.5053` (AlphaEvolve) |
| [`cap_set_8`](cap_set_8/) | Tier 2 (Combinatorics) | `numpy` | ~0.01s | `256.0` | `400.0` | `512.0` (FunSearch) |
| [`weibull_bin_packing`](weibull_bin_packing/) | Tier 2 (Generalization) | `numpy` | ~0.26s | `-12.93818` | `-3.14030` | `-0.68` / `-0.32` (FunSearch) |
| [`triton_fused_rmsnorm_swiglu`](triton_fused_rmsnorm_swiglu/) | Tier 3 (GPU Kernel) | `torch`, `triton`, CUDA | GPU-dep. | `1.0x` eager | syntax-valid | `2x–4x` fused BW-bound |

Notes on individual benchmarks:
- **`weibull_bin_packing`**: Optimizes `score = -train_excess_pct` over 5
  Weibull-5k training streams while reporting `neg_heldout_excess_pct` and
  `neg_generalization_gap_pct` over 3 held-out Weibull-10k streams so
  overfitting is immediately visible.
- **`triton_fused_rmsnorm_swiglu`**: Evaluates BF16 numerical accuracy
  (`max_abs_err <= 1.5e-2` vs FP32 reference) and CUDA-event median speedup
  across 4 LLM shapes (targeting memory-bandwidth-bound fusion such as DGX Spark
  GB10 `sm_121`). On CPU-only environments without `torch`/`triton`/CUDA, the
  evaluator returns a clean `EvalResult(passed=False, error="missing_gpu_deps")`
  without crashing.

## Running Benchmarks

### 1. Offline CI / Smoke Verification (`--backend mock`)

Every CPU benchmark ships with two score-improving `mock_responses` in its
`config.yaml` so you can verify the full pipeline offline:

```bash
uv run local-alphaevolve run \
  --task benchmarks/circle_packing_26 \
  --output runs/cp26_mock \
  --backend mock \
  --iterations 2

uv run local-alphaevolve inspect runs/cp26_mock
```

### 2. Live Evolution with a Coding-Agent CLI (`agy`, `claude`, `codex`)

Coding-agent CLIs are user-installed prerequisites (never bundled or installed
by `local-alphaevolve`). Run any benchmark with your preferred CLI backend:

```bash
# Antigravity CLI (default backend)
uv run local-alphaevolve run \
  --task benchmarks/heilbronn_triangle_11 \
  --output runs/heilbronn_agy \
  --backend agy \
  --effort high \
  --iterations 25

# Claude Code CLI
uv run local-alphaevolve run \
  --task benchmarks/cap_set_8 \
  --output runs/cap_set_claude \
  --backend claude \
  --effort high \
  --iterations 30

# OpenAI Codex CLI
uv run local-alphaevolve run \
  --task benchmarks/first_autocorrelation \
  --output runs/autocorr_codex \
  --backend codex \
  --effort high \
  --iterations 30

# Local OpenAI-compatible endpoint (vLLM / Ollama)
uv run local-alphaevolve run \
  --task benchmarks/moe_expert_placement \
  --output runs/moe_local \
  --backend openai \
  --api-base http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --iterations 50
```

### 3. Exact Checkpoint Resumption

Resume any benchmark run cleanly without losing archive, island, MAP-Elites, or
RNG state:

```bash
uv run local-alphaevolve run \
  --resume runs/heilbronn_agy \
  --extra-iterations 25
```

### 4. Running the GPU Kernel Benchmark (`triton_fused_rmsnorm_swiglu`)

Set `evaluator.python_bin` in `benchmarks/triton_fused_rmsnorm_swiglu/config.yaml`
to your CUDA/PyTorch/Triton virtual environment's Python binary (keep local
paths out of git commits), and configure `worker_envs` for multi-GPU workers:

```yaml
evaluator:
  evaluator_path: evaluator.py
  mode: function
  python_bin: /path/to/cuda-venv/bin/python
  timeout_seconds: 120.0
  worker_envs:
    - CUDA_VISIBLE_DEVICES: "0"
```

Then launch as usual:

```bash
uv run local-alphaevolve run \
  --task benchmarks/triton_fused_rmsnorm_swiglu \
  --output runs/triton_swiglu \
  --backend agy \
  --effort high \
  --iterations 20
```

## Pareto Higher-Is-Better Metric Contract

`ProgramArchive` maximizes **every** finite numeric entry in
`eval_result.metrics` when maintaining the Pareto front and per-metric elites.
All 9 benchmarks follow this contract strictly by negating lower-is-better
quantities (e.g. `neg_runtime_s`, `neg_latency_ms`, `neg_gap_to_sota`,
`neg_max_abs_err`, `neg_train_excess_pct`) and keeping raw descriptive stats in
`diagnostics` and MAP-Elites `features`.

## Attribution

- `circle_packing_26`, `heilbronn_triangle_11`, `max_min_ratio_16`, and
  `first_autocorrelation` are adapted from Google DeepMind's
  [AlphaEvolve](https://arxiv.org/abs/2506.13131) (`google-deepmind/alphaevolve`,
  Copyright 2026 Google LLC, Apache License 2.0) to stateless, fast-eval pure
  NumPy harnesses.
- `cap_set_8` and `weibull_bin_packing` are inspired by Google DeepMind's
  FunSearch benchmarks.
- `multimodal_optimization` is inspired by OpenEvolve black-box optimization
  benchmarks.
- `moe_expert_placement` is inspired by UCB-ADRS Expert Parallelism Load
  Balancer (EPLB) workloads.
