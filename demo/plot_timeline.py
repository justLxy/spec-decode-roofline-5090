import argparse
from pathlib import Path
import json
import math
from statistics import median
import sys
import yaml

# import matplotlib.pyplot as plt
# from matplotlib.ticker import PercentFormatter
# plt.rcParams["axes.prop_cycle"] = plt.cycler(
#     color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
# )

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.summarize_goodput import met


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot timelines of goodput replays"
    )

    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument(
        "--policies",
        type=str,
        default="nosd,k3,doc_table,ours_profile",
    )
    parser.add_argument("--bin", type=float, default=5)

    parser.add_argument("--duration", type=float, default=180)
    parser.add_argument("--slo", type=Path, default=REPO / "configs/slo.yaml")
    parser.add_argument("--output", type=Path, required=True)

    return parser.parse_args()


def load_run_data(run_dir, policy, seed):
    path = run_dir / f"{policy}_seed{seed}.json"

    with open(path, "r") as f:
        data = json.load(f)

    return data


def load_trace(run_dir, seed):
    path = run_dir / f"trace_seed{seed}.json"

    with open(path, "r") as f:
        data = json.load(f)

    return data



def get_bin_index(timestamp, bin_size):
    return math.floor(timestamp / bin_size)


def group_by_time(records, time_key, bin_size):
    if bin_size <= 0:
        raise ValueError("Bin size must be positive")

    bins = {}

    for record in records:
        timestamp = record[time_key]

        if timestamp < 0:
            continue

        index = get_bin_index(timestamp, bin_size)

        if index not in bins:
            bins[index] = []

        bins[index].append(record)

    return bins

def compute_arrival_rate(requests, bin_size):
    bins = group_by_time(requests, "arrival_s", bin_size)

    if not bins:
        return {}

    arrival_rate = {}

    for index in range(max(bins) + 1):
        count = len(bins.get(index, []))
        arrival_rate[index] = count / bin_size

    return arrival_rate



def compute_trace_arrival_rate(trace, bin_size):
    requests = []

    for record in trace:
        requests.append({"arrival_s": record["t"]})

    return compute_arrival_rate(requests, bin_size)


def compute_queue_metrics(timeline, bin_size):
    bins = group_by_time(timeline, "t", bin_size)

    running = {}
    waiting = {}

    for index, records in bins.items():
        running_total = 0
        waiting_total = 0

        for record in records:
            running_total += record["vllm:num_requests_running"]
            waiting_total += record["vllm:num_requests_waiting"]

        running[index] = running_total / len(records)
        waiting[index] = waiting_total / len(records)

    return running, waiting

def compute_spec_metrics(timeline, bin_size):
    if bin_size <= 0:
        raise ValueError("Bin size must be positive")

    totals = {}
    actual_k = {}
    acceptance_length = {}

    timeline = sorted(timeline, key=lambda record: record["t"])

    for i in range(1, len(timeline)):
        previous = timeline[i - 1]
        current = timeline[i]

        if current["t"] < 0:
            continue
            
        counter_keys = [
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total"
        ]

        if any(key not in current or key not in previous
               for key in counter_keys):
            continue

        drafts = (
            current["vllm:spec_decode_num_drafts_total"]
            - previous["vllm:spec_decode_num_drafts_total"]
        )

        draft_tokens = (
            current["vllm:spec_decode_num_draft_tokens_total"]
            - previous["vllm:spec_decode_num_draft_tokens_total"]
        )

        accepted = (
            current["vllm:spec_decode_num_accepted_tokens_total"]
            - previous["vllm:spec_decode_num_accepted_tokens_total"]
        )

        if drafts <= 0 or draft_tokens < 0 or accepted < 0:
            continue

        index = get_bin_index(current["t"], bin_size)

        if index not in totals:
            totals[index] = [0, 0, 0]

        totals[index][0] += drafts
        totals[index][1] += draft_tokens
        totals[index][2] += accepted

    for index, values in totals.items():
        drafts, draft_tokens, accepted = values

        actual_k[index] = draft_tokens / drafts
        acceptance_length[index] = 1.0 + accepted / drafts

    return actual_k, acceptance_length


def compute_median_tpot(requests, bin_size):
    bins = group_by_time(requests, "arrival_s", bin_size)

    median_tpot = {}

    for index, records in bins.items():
        values = []

        for record in records:
            if record.get("tpot_ms") is not None:
                values.append(record["tpot_ms"])

        if values:
            median_tpot[index] = median(values)

    return median_tpot


def compute_slo_attainment(requests, bin_size, slo):
    bins = group_by_time(requests, "arrival_s", bin_size)

    attainment = {}
    met_counts = {}

    for index, records in bins.items():
        count = 0

        for record in records:
            count += met(record, slo)

        met_counts[index] = count
        attainment[index] = count / len(records)

    return attainment, met_counts



def build_time_axis(duration, bin_size):
    if duration <= 0 or bin_size <= 0:
        raise ValueError("Duration and bin size must be positive")

    num_bins = math.ceil(duration / bin_size)

    times = []

    for index in range(num_bins):
        times.append(index * bin_size)

    return times


def align_metric(metric, num_bins, fill_value=float("nan")):
    values = []

    for index in range(num_bins):
        values.append(metric.get(index, fill_value))

    return values


def plot_timeline(run_dir, seed, policies, bin_size, slo, duration=180):

    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    )

    times = build_time_axis(duration, bin_size)
    num_bins = len(times)

    fig, axes = plt.subplots(
        5, 1, figsize=(12, 14), sharex=True
    )

    trace = load_trace(run_dir, seed)
    rates = compute_trace_arrival_rate(trace, bin_size)

    axes[0].plot(
        times, align_metric(rates, num_bins, 0.0)
    )

    axes[0].set_ylabel("Arrival Rate (req/s)")
    for policy in policies:
        data = load_run_data(run_dir, policy, seed)

        running, waiting = compute_queue_metrics(
            data["timeline"], bin_size
        )

        running_line, = axes[1].plot(
            times,
            align_metric(running, num_bins),
            label=f"{policy} running"
        )

        axes[1].plot(
            times,
            align_metric(waiting, num_bins),
            color=running_line.get_color(),
            linestyle="--",
            label=f"{policy} waiting"
        )

        actual_k, al = compute_spec_metrics(
            data["timeline"], bin_size
        )

        if actual_k:
            axes[2].plot(
                times,
                align_metric(actual_k, num_bins),
                color=running_line.get_color(),
                label=policy
            )

        median_tpot = compute_median_tpot(
            data["requests"], bin_size
        )

        axes[3].plot(
            times,
            align_metric(median_tpot, num_bins),
            color=running_line.get_color(),
            label=policy
        )

        attainment, met_counts = compute_slo_attainment(
            data["requests"], bin_size, slo
        )

        axes[4].plot(
            times,
            align_metric(attainment, num_bins),
            color=running_line.get_color(),
            label=policy
        )

    axes[1].set_ylabel("Requests")
    axes[1].legend()
    axes[2].set_ylabel("Actual K")
    axes[2].legend()
    axes[3].set_ylabel("Median TPOT (ms)")
    axes[3].legend()

    axes[4].set_ylabel("SLO Attainment")
    axes[4].legend()
    axes[3].axhline(
        y=slo["tpot_ms"],
        color="gray",
        linestyle="--",
        label="TPOT SLO"
    )
    axes[3].legend()

    axes[4].set_ylim(0, 1.05)
    axes[4].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[4].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, duration)

    fig.tight_layout()
    return fig, axes


def main():
    import matplotlib.pyplot as plt

    args = parse_args()
    

    policies = args.policies.split(",")

    with open(args.slo, "r") as f:
        slo = yaml.safe_load(f)

    fig, axes = plot_timeline(
        args.run,
        args.seed,
        policies,
        args.bin,
        slo,
        args.duration
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(args.output, dpi=200)
    plt.close(fig)

    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    main()