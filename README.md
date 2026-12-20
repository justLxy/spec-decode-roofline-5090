# HPML Final Project: When Does Speculative Decoding Stop Paying Off? Roofline-Guided Speculation-Length Control in vLLM on an RTX 5090

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

[![Unit Tests](https://github.com/justLxy/spec-decode-roofline-5090/actions/workflows/tests.yml/badge.svg)](https://github.com/justLxy/spec-decode-roofline-5090/actions/workflows/tests.yml)

[Reproduce the main result without a GPU](#66-quickstart-headline-result) · [Results](#4-results-summary) · [Final report](deliverables/Team23_HPML_Final_Report.pdf)

---

## Team Information

- **Team ID:** 23
- **Members:**
  - Xuanyi Lyu (xl3693, GitHub: [@justLxy](https://github.com/justLxy)): coordination and experiment design, vLLM integration of dynamic speculation and the speculation-length policies
  - Jinyi Wang (jw3859, GitHub: [@chihiro1412](https://github.com/chihiro1412)): pinned environment and no-SD baseline, RTX 5090 roofline analysis and the per-task breakdown of the goodput replays
  - Yuanyi Liu (yl6431, GitHub: [@leoyliu](https://github.com/leoyliu)): decode-step profiling analysis, held-out evaluation of the step-time cost model and consistency tests for the result summaries
  - Yunhao Xiao (yx3063, GitHub: [@Ben-Xiao03](https://github.com/Ben-Xiao03)): Spec-Bench split and arrival traces, correctness and task-quality checks, the result tables and the LongBench prompts
  - Boshu Dou (bd2847, GitHub: [@CodyKen](https://github.com/CodyKen)): held-out goodput evaluation, the timeline demo, CI and the reproduction tests

### Contribution Statements

- **Xuanyi Lyu:** I coordinated the project and drafted the experiment plan with the team, including the calibration and held-out split and the three hypotheses we registered in the proposal. I integrated EAGLE-3 dynamic speculation into vLLM 0.29.0 with the two patches in `scripts/patch_vllm.py`, and I built the profile, lookup and queue-aware K tables in `src/specdec5090/policy/` using GPU timings and calibration measurements. I led workflow steps 04 and 05.
- **Jinyi Wang:** I established the pinned software environment and the no-speculative-decoding baseline used in subsequent comparisons (step 01). For the roofline bottleneck analysis (step 03), I implemented `scripts/plot_roofline.py` to place the measured decode GEMMs on the RTX 5090 roofline and identify its 117 FLOP/byte ridge point. I also implemented `scripts/analyze_per_task.py` and `tests/test_per_task.py` to break down the held-out Spec-Bench goodput replays by task. The analysis found the largest median TPOT speedup for math reasoning (2.28x) and the smallest for translation (1.65x).
  - *Commit attribution note:* Some of my earlier commits were authored with an email address that was not linked to my GitHub account. As a result, GitHub's contributor view may undercount or fail to associate those commits with [@chihiro1412](https://github.com/chihiro1412). The commits remain in the repository history under my name, and subsequent commits use my verified GitHub no-reply address.
- **Yuanyi Liu:** My part focused on explaining why step time grows with load and on checking whether our cost model can predict it.
  - **Profiling:** I analyzed and presented the decode-step results: linear-layer GEMMs make up 86% of a step at one request, their time jumps 42% between 32 and 48 requests, and GPU idle time stays below 0.3 ms per step, so CPU scheduling is not the bottleneck.
  - **Cost-model evaluation:** I built `scripts/eval_costmodel.py` to test the linear and knee step-time models on held-out concurrencies, context lengths and Spec-Bench. The knee models fit better (3.4–3.6% vs 6.2% error), but only the linear model matched the measured switch to K = 1 at 48 requests, which is why we kept the measured K tables for the replays.
  - **Data checks:** Earlier in the project, I added `tests/test_summaries.py` so that CI catches problems in the committed results: missing columns, fewer than three repetitions, means outside their 95% CIs and duplicate grid points in the E1 and E2 summaries, an SLO or seed count in E7 that disagrees with `configs/slo.yaml`, and K tables that are not contiguous or let K grow with batch size.
  - **Beyond the code:** I helped draft the proposal's profiling and roofline plan, contributed to the final report and slides, and prepared my section of the final presentation and its Q&A. I also took part in the twice-weekly team meetings, kept meeting notes, helped coordinate communication across the team and reviewed teammates' code before it was merged.
- **Yunhao Xiao:** I worked on the workload side of the measurements (step 02): the per-task Spec-Bench calibration and test split and the open-loop arrival traces used in the goodput replays. For validation (step 07), I worked on the token-matching correctness check and the paired GSM8K and HumanEval comparisons against the −1 pp non-inferiority margin. I wrote `scripts/export_tables.py`, which turns the result summaries into the tables in `docs/results_tables.md`. I also added the LongBench prompts for testing H3 on real long text (`src/specdec5090/workloads/longbench.py`): 80 documents from four subsets, each cut to 2K and 8K tokens and split evenly into calibration and test sets. We have not run these prompts on the GPU.
- **Boshu Dou:** I conducted the held-out end-to-end goodput evaluation, where fixed K = 3 achieved 1.88x and 2.74x SLO goodput over non-speculative decoding under moderate and high loads, respectively. For the timeline demo, I implemented demo/plot_timeline.py to reconstruct request arrival rates, running and waiting queues, executed speculation lengths, median TPOT, and SLO attainment from raw experiment logs. I generated timeline visualizations for both load settings to illustrate the queue accumulation associated with dynamic policies switching to K = 0. I also added tests/test_timeline.py to document and validate the visualization pipeline. To improve project reproducibility, I set up the GitHub Actions workflow in .github/workflows/tests.yml and implemented tests/test_reproduce_summaries.py to reconstruct experimental summaries from raw data and verify their consistency with the reported results. I also contributed to the final report and slides and prepared the timeline demo for the final presentation.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/justLxy/spec-decode-roofline-5090 |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090 |
| Final report | [`deliverables/Team23_HPML_Final_Report.pdf`](deliverables/Team23_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team23_HPML_Final_Presentation.pptx`](deliverables/Team23_HPML_Final_Presentation.pptx) |

The files submitted to CourseWorks must match those in [deliverables/](deliverables/).

---

## 1. Problem Statement

We study **inference** with Llama-3.1-8B-Instruct in vLLM on one RTX 5090. At low concurrency, memory bandwidth limits decoding, so the model can check several draft tokens in a single pass for little extra time. As more requests arrive, how many tokens should EAGLE-3 draft per request (K)? We test whether shortening drafts as the batch grows helps more requests meet their latency targets.

---

## 2. Model and Setup

- **Model:** [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) (BF16 target) and [EAGLE-3](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B/tree/ada412b672e293d682423de84a095447bf38a637) (0.85 GB draft head). [Model revisions](configs/env.yaml) are fixed for all experiments.
- **Framework:** vLLM 0.29.0 with Model Runner V2 and FULL plus PIECEWISE CUDA graphs, PyTorch 2.13.0 (CUDA 12.9 build), FlashInfer 0.6.18, Triton 3.7.1, lm-evaluation-harness 0.4.13
- **Dataset:**
  - [Spec-Bench](https://github.com/hemingkx/Spec-Bench) (Apache-2.0): 480 prompts in 6 tasks, split 40/40 per task into calibration and test sets (`configs/splits/specbench_split.json`)
  - Random token prompts of 512 and 2,048 tokens from `vllm bench`, used for step-time calibration
  - [GSM8K](https://github.com/openai/grade-school-math) (1,319 test problems, MIT) and [HumanEval](https://github.com/openai/human-eval) (164 problems, MIT), evaluated with lm-evaluation-harness
- **vLLM changes:** [Our patch](scripts/patch_vllm.py) fixes a startup crash by skipping CUDA graph expansion for the draft head. It also lets the scheduler switch to a second table when requests are waiting. We enabled this option only in the queue-aware calibration runs.
- **Hardware:** 1x NVIDIA GeForce RTX 5090 (32 GB, sm_120, 1.79 TB/s, 209.5 dense BF16 TFLOPS), driver 580.159.03, AMD EPYC 7K62 with 24 vCPUs, Ubuntu 24.04, Python 3.12, rented on Vast.ai. The instance fingerprint is in `results/summary/env_vast5090.txt`.

We used greedy decoding, disabled prefix caching and set the KV cache budget to 9.5 GiB. **Goodput** counts requests per second that meet both [service-level objectives (SLOs)](configs/slo.yaml). Time to first token (TTFT) must be at most 1,000 ms, and average time per output token after the first (TPOT) must be at most 20 ms.

---

## 3. Baseline, Bottleneck and Optimizations

**Baseline.** Ordinary decoding (`nosd`) loads only the target model. In the `k0` control, the draft head stays in memory but makes no proposals. This lets us measure the cost of keeping it loaded.

**Bottleneck.** At one token per step, the linear layers used 95% of the GPU's peak memory bandwidth. In a [cuBLAS benchmark](results/summary/e3_gemm_microbench.json), matrix multiplication time rose from 11.5 ms at 32 positions to 15.9 ms at 48. A decode batch of B requests checks B × (K + 1) positions, so a longer draft reaches this jump sooner.

**Policy design.** We used GPU timings and acceptance rates to build the profile table. It caps K at 3 and reduces it as the batch approaches 128 positions per step. The lookup table uses the fastest measured K at each calibration concurrency, with a rule that K cannot increase as the batch grows. We built both [tables](src/specdec5090/policy/tables.py) from these measurements. We used the [step-time model](results/summary/e4_costmodel_eval.json) separately to predict the switch to shorter drafts.

| Hypothesis | Experiment | Expected result | What we found |
| --- | --- | --- | --- |
| H1. Shorter drafts become useful earlier on the 5090. | Compare [fixed draft lengths](results/summary/e2_specbench.csv) with the documented table. | Predict the first switch to K = 1 within one grid step. | The linear model predicted the observed switch at 48 requests. The documented table still used K = 3 there. |
| H2. A measured table improves goodput. | Replay the same unseen arrivals with five policies. | Beat both fixed K = 3 and the documented table with positive 95% confidence intervals for both gains. | Neither table beat K = 3. The profile table came close at moderate load and averaged 0.76 fewer requests/s under overload. |
| H3. Context length has a small effect on the best K. | Compare random prompts of [512](results/summary/e2_ctx512.csv) and [2,048](results/summary/e2_ctx2k.csv) tokens. | A small shift in where ordinary decoding wins. | The first win moved from 32 to 16 requests on the shared grid. We only tested low-acceptance random prompts here. |

---

## 4. Results Summary

**Headline result.** On held-out Spec-Bench traces at moderate load, fixed K = 3 raised goodput from 3.90 to 7.32 requests/s on one RTX 5090.

We selected K = 3 on the calibration split and kept it fixed for both loads. The baseline is ordinary decoding without the draft head.

| Metric | No SD | Fixed K = 3 | Change | Evidence |
| --- | --- | --- | --- | --- |
| Goodput, held-out traces, moderate load (req/s) | 3.90 [3.57, 4.23] | 7.32 [6.69, 7.96] | 1.88x | [Moderate replay](results/summary/e7_goodput_main.json) |
| Goodput, held-out traces, high load (req/s) | 1.13 [0.80, 1.47] | 3.11 [2.55, 3.66] | 2.74x | [High replay](results/summary/e7_goodput_high.json) |
| SLO attainment, moderate load | 52.6% | 98.8% | +46.2 pp | [Moderate replay](results/summary/e7_goodput_main.json) |
| Median TPOT, moderate load (ms) | 19.4 | 9.2 | -53% | [Moderate replay](results/summary/e7_goodput_main.json) |
| Mean TPOT, 1 request, Spec-Bench (ms) | 10.10 | 5.92 | -41% | [Spec-Bench grid](results/summary/e2_specbench.csv) |
| Mean TPOT, 32 requests, Spec-Bench (ms) | 17.97 | 15.15 | -16% | [Spec-Bench grid](results/summary/e2_specbench.csv) |
| Throughput, 32 requests, Spec-Bench (output tok/s) | 1,469 | 1,783 | +21% | [Spec-Bench grid](results/summary/e2_specbench.csv) |
| GSM8K exact match | 84.91% | 84.76% | -0.15 pp [-1.06, +0.76] | [GSM8K](results/summary/e9_quality_20261110_200444.json) |
| HumanEval pass@1 | 68.90% | 67.68% | -1.22 pp [-3.05, 0.00] | [HumanEval](results/summary/e9_quality_20261110_202457.json) |
| KV cache capacity at a fixed 9.5 GiB (tokens) | 77,824 | 75,456 | -3% | [KV allocation](results/summary/e0_smoke_20261110_001104.json) |

Brackets give 95% confidence intervals across trace seeds for goodput and paired bootstrap intervals for accuracy differences. Changes marked **pp** are percentage points.

**How we measured performance**

- **Closed loop.** We replaced each completed request to maintain a fixed concurrency. After one warm-up, we ran three repetitions of max(16, 4 × concurrency) prompts. Spec-Bench outputs stopped at EOS or 256 tokens. Random-prompt outputs always contained 256 tokens.
- **Open loop.** Each policy received the same requests at the same scheduled times, even when a queue formed. We used three held-out seeds per load, each lasting 180 seconds. Arrival rates rose and fell, peaking at 14 or 30 requests/s. The client timed streamed tokens end to end.
- **GPU timing.** Nsight Systems captured 64 steps per configuration. For the cuBLAS benchmark we used CUDA events with synchronization, five warm-ups and 50 timed iterations.

---

## 5. Repository Structure

```
.
├── configs/                 # model revisions, workloads, SLOs and data split
├── data/                    # Spec-Bench prompts and calibration/test files
├── src/specdec5090/         # serving, policies, cost models and analysis
├── scripts/                 # setup, experiments, summaries and plots
├── results/
│   ├── raw/                 # closed-loop measurements and replay logs
│   └── summary/             # metrics used in the report
├── figures/report/          # figures in PDF and PNG
├── demo/                    # replay timeline
├── docs/                    # setup notes and generated tables
├── tests/                   # unit and reproduction tests
└── deliverables/            # report and slides
```

---

## 6. How to Reproduce

### 6.1 Environment

For a local check, use Python 3.12 and install the analysis and test dependencies. This skips the Linux GPU packages in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/justLxy/spec-decode-roofline-5090.git
cd spec-decode-roofline-5090
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' matplotlib
python -m pytest -q
```

For the full GPU experiments, start on a fresh Linux instance with one RTX 5090. See the [setup notes](docs/vastai_setup.md) and [recorded environment](results/summary/env_vast5090.txt).

```bash
git clone https://github.com/justLxy/spec-decode-roofline-5090.git /workspace/hpml && cd /workspace/hpml
bash scripts/setup_remote.sh
source /workspace/venv/bin/activate
export HF_HOME=/workspace/.hf_home
hf auth login                         # Llama-3.1 is gated
wandb login
bash scripts/download_models.sh       # pinned revisions, sha256 printed after download
bash scripts/collect_env.sh           # GPU UUID, driver, clocks and package versions
```

The GPU runs used Python 3.12, CUDA 12.9 wheels and driver 580.159.03. The commands assume a 32 GB RTX 5090, access to the gated Llama checkpoint and a W&B account for logging.

### 6.2 Data

The [calibration](data/processed/specbench_calibration.jsonl) and [test](data/processed/specbench_test.jsonl) files are already in the repository. To rebuild the split from the pinned source, run the following from the repository root.

```bash
mkdir -p data/raw/specbench && curl -L -o data/raw/specbench/question.jsonl \
  https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl
python -m specdec5090.workloads.specbench --question-file data/raw/specbench/question.jsonl --out-dir data/processed
```

The benchmark generates random tokens locally. The evaluation harness downloads GSM8K and HumanEval.

### 6.3 Baseline and Optimized Runs

Use the GPU environment from Section 6.1. The first two sweeps cover the main grid. The third covers the additional high-concurrency points. On Spec-Bench, we bypass the conservative KV capacity estimate and check for preemptions in the measurements.

```bash
python scripts/smoke_test.py
settings=nosd,k0,k1,k2,k3,k4,k5,doc_table
python scripts/run_fixed_k_grid.py --settings "$settings" --contexts ctx512,ctx2k --reps 3
python scripts/run_fixed_k_grid.py --settings "$settings" --contexts specbench --reps 3 --no-kv-skip
python scripts/run_fixed_k_grid.py --settings nosd,k0,k1,k2,k3 --contexts specbench \
  --concurrency 96,128,160 --reps 3 --no-kv-skip
```

The replay uses the two tables frozen before testing. Each triple gives the first batch size, last batch size and K. The default duration is 180 seconds. We write new summaries separately so they can be compared with the committed results.

```bash
tables='{"ours_profile":[[1,32,3],[33,42,2],[43,64,1],[65,512,0]],"ours_lookup":[[1,2,4],[3,39,3],[40,128,1],[129,512,0]]}'
policies=nosd,k3,doc_table,ours_profile,ours_lookup
mkdir -p results/reproduced
for load in main high; do
  if [ "$load" = main ]; then lo=1; hi=14; else lo=2; hi=30; fi
  python scripts/run_goodput.py --policies "$policies" --tables "$tables" \
    --seeds 101,102,103 --rate-lo "$lo" --rate-hi "$hi" --tag "$load" || break
  run=$(ls -dt results/raw/e7/????????_??????_"$load" | head -1)
  python scripts/summarize_goodput.py "$run" --ref k3 \
    --out "results/reproduced/e7_goodput_$load.json"
done
```

To rebuild the calibration grid, model evaluation and per-task comparison from the **committed logs**, use these commands. We fit the models on random prompts and checked them against Spec-Bench calibration runs.

```bash
mkdir -p results/reproduced
grid=results/raw/e2
python scripts/summarize_grid.py "$grid"/20261110_{005501,064430,171854}/rows.jsonl \
  --out results/reproduced/e2_specbench.csv
python scripts/eval_costmodel.py --fit "$grid"/20261110_{021734,042842} \
  --validate "$grid"/20261110_{005501,064430,171854} \
  --out results/reproduced/e4_costmodel_eval.json --fig-dir results/reproduced
python scripts/analyze_per_task.py --out results/reproduced/e7_per_task.json \
  --figure results/reproduced/fig9_per_task
```

### 6.4 Evaluation

Run HumanEval in an isolated environment because it executes generated code.

```bash
python scripts/check_correctness.py --settings k3,doc_table --n 200     # E8 greedy token matching vs no SD
HF_ALLOW_CODE_EVAL=1 python scripts/run_quality.py --policy k3          # E9 GSM8K and HumanEval, paired with no SD
```

### 6.5 Profiling

The first capture measures decode steps on fixed-length prompts. The second compares K = 0 and K = 3 on Spec-Bench calibration prompts at 128 concurrent requests. Both require Nsight Systems on the GPU host.

```bash
mkdir -p results/reproduced
for context in ctx512 specbench; do
  if [ "$context" = ctx512 ]; then
    settings=nosd,k0,k1,k3
    concurrency=1,16,32,48
  else
    settings=k0,k3
    concurrency=128
  fi
  python scripts/run_profile.py --settings "$settings" --concurrency "$concurrency" \
    --context "$context" || break
  trace=$(ls -dt data/traces/e3_????????_?????? | head -1)
  python scripts/analyze_profile.py "$trace" --out "results/reproduced/e3_$context.json"
done
python scripts/gemm_microbench.py --out results/reproduced/e3_gemm_microbench.json
```

<details>
<summary>Inspect prefill time in a new 128-request capture</summary>

The [128-request summary](results/summary/e3_breakdown_20261110_180148.json) covers decode-only steps. The original Nsight traces are too large for the repository. To inspect steps with prefill after a fresh capture, run the following in the same shell with `trace` pointing to the Spec-Bench trace directory. It groups complete step intervals by the NVTX prefill count and reports the share of elapsed time spent on mixed steps.

```bash
python - "$trace" <<'PYTHON'
import statistics
import sys
from pathlib import Path
from scripts.analyze_profile import projection

for report in sorted(Path(sys.argv[1]).glob("*_specbench_c128.nsys-rep")):
    steps = projection(report)
    intervals = [(a["n_prefill"], (b["gpu_start"] - a["gpu_start"]) / 1e6)
                 for a, b in zip(steps, steps[1:])]
    mixed = [ms for count, ms in intervals if count > 0]
    if mixed:
        share = sum(mixed) / sum(ms for _, ms in intervals)
        print(report.stem, f"median {statistics.median(mixed):.1f} ms, {share:.1%} of time")
    else:
        print(report.stem, "no prefill steps captured")
PYTHON
```

</details>

### 6.6 Quickstart: Headline Result

Use the [local setup](#61-environment) and run these commands from the repository root. The first command recomputes goodput from the committed replay logs, checks the policy means against both summaries and prints request-level bootstrap intervals. Table V reports paired intervals across the three trace seeds. The second rebuilds the report figures. Neither command starts a model server.

```bash
bash scripts/quickstart.sh
python scripts/make_report_figures.py
```

To regenerate the paired intervals in Table V, use the same reference policy for each replay. The printed `seed-t` column gives the intervals for fixed K = 3 minus each other policy.

```bash
mkdir -p results/reproduced
for run in 20261110_153312_main 20261110_162559_high; do
  python scripts/summarize_goodput.py "results/raw/e7/$run" --ref k3 \
    --out "results/reproduced/e7_goodput_${run##*_}.json"
done
```

See the [timeline demo](demo/README.md) to inspect one high-load replay.

**Checkpoints.** We trained no weights. Local analysis needs no checkpoints. GPU runs require access to [Meta's gated Llama checkpoint](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and the EAGLE-3 draft head linked in Section 2.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090
- **Platform:** Weights & Biases
- **Run tags:** filter by `baseline` for ordinary decoding or `optimized` for fixed K = 3. [Tagging script](scripts/tag_wandb_runs.py)
- **Run groups:** `E2` records the closed-loop grid by setting and concurrency. `E7` records replay metrics by policy and seed. The two held-out groups are `E7-20261110_153312` (moderate) and `E7-20261110_162559` (high).
- **Comparison:** [Team 23: baseline (no SD) vs optimized (EAGLE-3, fixed K = 3)](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/reports/Team-23:-baseline-(no-SD)-vs-optimized-(EAGLE-3,-fixed-K-=-3)--VmlldzoxODQ0MDk1OA==) shows goodput and latency by trace seed, plus throughput and TPOT by concurrency.

The 56 original W&B runs contain 615 closed-loop measurements and 46 individual replays. Each run has system metrics, including GPU utilization and allocated memory. We used pretrained models for inference, so there are no training curves.

We also imported 21 records from saved files. Filter by `historical-import` to see them. Each record links to the source files in its config and includes a table named `archive/measurements`. The W&B timestamp is the import time. We did not reconstruct missing GPU time series. The eight records tagged `analysis` reuse earlier measurements and do not count as new trials.

<details>
<summary>Open the W&B records by experiment</summary>

| Experiment | What to inspect |
| --- | --- |
| E0 · Startup and memory | [Initial checks](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e0231936), [runner compatibility](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e0234519), [patched tables](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e0235931) and [fixed KV budget](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e0001104). The first two checks include failed starts. |
| E1 · Baseline | The [no-SD baseline](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/ub4dih5h) was logged with the E2 grid. |
| E2 · Fixed concurrency | Compare [no SD](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/9hj9cyxs) and [K = 3](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/t1edli18) on Spec-Bench. Filter by `E2` for the other settings. |
| E3 · GPU profiling | [Decode kernels](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e3072344), [128 requests](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e3180148), [dynamic overhead control](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e3182307) and [cuBLAS timings](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e3gemm). Kernel times use the corrected decode-only breakdown. |
| E4 · Timing model | [Preliminary fit](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e4prelim), [linear fit](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e4linear), [knee fit](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e4knee) and [final comparison](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e4eval). |
| E5 and E6 · Policy analysis | [Frozen batch-size tables](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e5tables) and [queue-aware calibration](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e6queue) summarize E7 replays. |
| E7 · Open-loop replay | Moderate load, [no SD](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/gfwje880) and [K = 3](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/ffdx7flv). High load, [no SD](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/kdzi3fw3) and [K = 3](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/8yq5ek2n). See the [task breakdown](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e7tasks). The [partial pilot](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e7pilot) is excluded. |
| E8 · Correctness | [Token matching](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e8match) compares each policy with no SD and includes the batch-invariant rerun. |
| E9 · Task quality | [GSM8K](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e9gsm) and [corrected HumanEval](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e9humaneval) are the reported evaluations. The [first HumanEval attempt](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e9badchat) used an incompatible prompt format and is excluded. |
| E10 · Context length | [Random prompts at 512 and 2,048 tokens](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/runs/hp23e10context) reuse E2 measurements. We did not run LongBench or the 8K grid. |

</details>

---

## 8. Correctness, Trade-offs and Observations

**Correctness.** We compared each policy with ordinary decoding on 200 prompts. Fixed K = 3 matched the full output on 99 prompts and the documented table on 106. Across both comparisons, 123 distinct prompts diverged. All 123 matched on rerun in batch-invariant mode. This is consistent with batch-dependent rounding, though the rerun cannot establish the exact cause. [Token-level results](results/summary/e8_correctness_20261110_151601.json)

**Task quality.** We required the lower bound of the 95% confidence interval for the accuracy change to exceed −1 percentage point. It was −1.06 on GSM8K and −3.05 on HumanEval. Neither test ruled out a loss of one percentage point.

**What we learned**

- **The fastest draft length depended on concurrency.** At 48 concurrent requests, K = 1 was fastest. At 128, ordinary decoding and K = 1 averaged 44.67 and 44.88 ms per token. The [grid](results/summary/e2_specbench.csv) shows no consistent cutoff beyond which ordinary decoding always won.
- **The fixed policy held up during bursts.** Under overload, K = 3 reached 3.11 requests/s, compared with 2.29–2.35 for the three tables. Even the best policy met both targets for only 19.6% of requests. With three seeds, the interval for the gain over the profile table included zero.
- **Batch size missed part of the workload.** In short calibration captures, steps that included prefill took about 157 ms at K = 0 and 160 ms at K = 3. This may help explain the replay result. The captures began during prompt processing, so they cannot establish how often this happened throughout the replay.
- **Reacting to the queue helped only partly.** On [high-load calibration traces](results/summary/e7_goodput_cal_high.json), switching to K = 3 when requests waited raised goodput from 2.15 to 2.31 requests/s. Fixed K = 3 reached 2.62, so we kept it.
- **Loading the draft head had a cost.** At the same memory budget, KV capacity fell by about 3%. Keeping the head loaded with K = 0 also made decoding 4–7% slower than ordinary decoding across the [Spec-Bench grid](results/summary/e2_specbench.csv).

![Goodput of each policy on held-out Spec-Bench traces](figures/report/goodput.png)

![Waiting requests, executed K and median TPOT during the high-load replay](figures/report/timeline_high.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

The team designed all experiments, ran all GPU benchmarks and profiling captures, wrote the core code and analysis and drafted the report and README. We used generative AI in a supporting role for language editing, concept clarification, debugging suggestions and plotting boilerplate. All adopted code was modified and tested by the team, and all wording changes were reviewed individually to preserve our intended meaning.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude, Gemini | Language polishing, grammar fixes and conciseness edits on team-authored drafts | `README.md`; final report (Sections I to VI) | Reviewed every wording change against our drafts and `results/summary/` so all numbers and technical claims matched our measurements and intent |
| Claude, Gemini | Clarifying unfamiliar systems concepts, including vLLM Model Runner V2 CUDA-graph sizing, roofline arithmetic intensity and Nsight Systems trace fields | Background study only (no files modified directly) | Cross-checked explanations against the vLLM 0.29.0 source code, the NVIDIA Blackwell white paper and our Nsight Systems and cuBLAS measurements |
| Claude, Gemini | Troubleshooting errors and comparing implementation options when stuck on bugs, including the Model Runner V2 dynamic-SD crash and replay edge cases | Selected debugging edits in `scripts/patch_vllm.py`, `src/specdec5090/` and `scripts/` | Rewrote and adapted every adopted suggestion, reviewed diffs in team pull requests and verified with `pytest` (117 unit and reproduction tests) and `scripts/quickstart.sh` |
| Claude, Gemini | Drafting matplotlib layout, styling and multi-panel subplot code for figures whose metrics and structure we chose | `scripts/make_figures.py`, `scripts/make_report_figures.py`, `scripts/make_slide_figures.py`, `scripts/plot_roofline.py`, `demo/plot_timeline.py` | Regenerated all plots directly from `results/summary/` and `results/raw/`, checked plotted values against `docs/results_tables.md` and inspected every rendered figure |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team23_2026hpml,
  title  = {When Does Speculative Decoding Stop Paying Off? Roofline-Guided Speculation-Length Control in vLLM on an RTX 5090},
  author = {Lyu, Xuanyi and Wang, Jinyi and Liu, Yuanyi and Xiao, Yunhao and Dou, Boshu},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/justLxy/spec-decode-roofline-5090}
}
```

**Contact:** open a GitHub Issue on this repository.
