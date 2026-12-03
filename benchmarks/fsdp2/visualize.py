import argparse
import json

import matplotlib.pyplot as plt


# Output file prefix of each run of `main.py` and its label, in plotting order
RUNS = {
    "torch_optimizer_before_fsdp_not_fixed": "Optimizer Before FSDP (w/o fix)",
    "torch_optimizer_before_fsdp_fixed": "Optimizer Before FSDP (w/ fix)",
    "torch_optimizer_after_fsdp": "Optimizer After FSDP",
    "accelerate": "Accelerate",
}
COLORS = ["#2ecc71", "#e74c3c", "#3498db", "#f1c40f"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, help="Directory containing the memory usage data")
    parser.add_argument(
        "--memory_threshold",
        type=int,
        default=0,
        help="Memory threshold to filter data that is below this value (only filters 1st `--filter_partition` of the points which should roughly correspond to the model loading)",
    )
    parser.add_argument(
        "--filter_partition",
        type=float,
        default=1 / 3,
        help="Partition to drop data from that are below the memory threshold",
    )
    return parser.parse_args()


def filter_data(data, memory_threshold, filter_partition, key):
    "Returns the timestamps and the `key` series without the points of the first partition under the threshold."
    partition_end = int(len(data["timestamps"]) * filter_partition)
    kept = [
        point
        for i, point in enumerate(zip(data["timestamps"], data[key]))
        if i >= partition_end or point[1] >= memory_threshold
    ]
    return [t for t, _ in kept], [memory for _, memory in kept]


def plot_memory_usage(data, labels, memory_threshold, filter_partition, key, kind):
    fig, ax = plt.subplots(figsize=(15, 5))
    for data_item, label, color in zip(data, labels, COLORS):
        timestamps, memory = filter_data(data_item, memory_threshold, filter_partition, key)
        ax.plot(timestamps, memory, label=label, color=color, linewidth=2)

    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(f"{kind} Memory (GB)", fontsize=12)
    ax.set_title(f"{kind} Memory Usage Over Time", fontsize=14, pad=15)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    return fig


def compare_memory_usage(data, labels, memory_threshold, filter_partition):
    "Returns the figure of the allocated memory and the one of the reserved memory."
    plt.style.use("seaborn-v0_8")
    return [
        plot_memory_usage(data, labels, memory_threshold, filter_partition, f"{kind.lower()}_memory", kind)
        for kind in ("Allocated", "Reserved")
    ]


if __name__ == "__main__":
    args = parse_args()
    data = []
    for run in RUNS:
        with open(f"{args.dir}/{run}_memory_usage.json") as f:
            data.append(json.load(f))

    figures = compare_memory_usage(data, list(RUNS.values()), args.memory_threshold, args.filter_partition)
    for fig, kind in zip(figures, ("allocated", "reserved")):
        fig.savefig(f"{args.dir}/{kind}_memory.png")
