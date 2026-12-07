# Goodput Replay Timeline

This demo visualizes speculative decoding policies
under changing request arrival rates using the
existing E7 replay data.

## Usage

Run the following commands from the repository root.

Install the required dependencies:

```bash
pip install -e ".[dev]" matplotlib
```

Generate the moderate-load timeline:

```bash
python demo/plot_timeline.py \
    --run results/raw/e7/20261110_153312_main \
    --seed 101 --bin 5 \
    --output figures/fig7_timeline_main.png
```

Generate the high-load timeline:

```bash
python demo/plot_timeline.py \
    --run results/raw/e7/20261110_162559_high \
    --seed 101 --bin 5 \
    --output figures/fig7_timeline_high.png
```

Use `.pdf` instead of `.png` in the output path
to generate PDF figures.

## Arguments

| Argument | Description | Default |
|---|---|---|
| `--run` | Replay data directory | Required |
| `--seed` | Replay seed | 101 |
| `--policies` | Comma-separated policies | nosd,k3,doc_table,ours_profile |
| `--bin` | Window size in seconds | 5 |
| `--duration` | Timeline duration in seconds | 180 |
| `--slo` | SLO configuration file | configs/slo.yaml |
| `--output` | Output figure path | Required |

## Timeline Panels

1. **Arrival Rate:** Requests arriving per second
   within each window, computed from the shared trace.

2. **Running and Waiting Requests:** Average numbers
   of running and waiting requests within each window.

3. **Actual K:** Ratio of draft token increments to
   draft count increments for speculative policies.
   Windows with missing counters or no new drafts
   are omitted.

4. **Median TPOT:** Median TPOT of requests arriving
   within each window. Missing TPOT values are skipped.
   The dashed line represents the 20 ms TPOT SLO.

5. **SLO Attainment:** Fraction of arriving requests
   meeting the SLO criteria, computed using `met()`
   from `scripts/summarize_goodput.py`.

## Results

### Moderate Load

![Moderate-load timeline](../figures/fig7_timeline_main.png)

For seed 101, the arrival rate peaks at approximately
16 requests per second. Speculative decoding keeps
median TPOT below 15 ms during the peak, while
no speculation reaches approximately 28 ms.

Fixed K=3 maintains comparable or better SLO
attainment than the documented dynamic table.

### High Load

![High-load timeline](../figures/fig7_timeline_high.png)

The arrival rate peaks at approximately 32 requests
per second. All policies experience substantial
SLO degradation during the overload period.

Fixed K=3 limits the peak waiting queue to approximately
210 requests, compared with 440 for the documented
table and 400 for the profile-derived policy.

Fixed K=3 also maintains lower median TPOT and
recovers SLO attainment earlier.

The Actual K curves for the adaptive policies end
because their cumulative draft counters stop
increasing. Actual K is undefined when no new
drafts are recorded.

These observations are consistent with H2 not being
supported. The figures illustrate seed 101 and
do not establish statistical significance on their own.

## Validation

```bash
python -m pytest -q tests/test_timeline.py
```

The tests verify metric aggregation, missing values,
time alignment, and goodput consistency against
the original moderate-load and high-load summaries across four
policies and three seeds.