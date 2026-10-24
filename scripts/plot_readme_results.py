from __future__ import annotations

import argparse
import json
from pathlib import Path


COLORS = {
    "vendor": "#0072B2",
    "v7": "#7A7A7A",
    "m1": "#D55E00",
    "mma": "#009E73",
    "short": "#6C757D",
    "medium": "#0072B2",
    "long": "#D55E00",
}


def load_data(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"unsupported chart-data schema in {path}")
    return data


def render_e2e_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["e2e_recheck_vllm017"]
    rows = result["rows"]
    figure, axis = plt.subplots(figsize=(12, 6.4))
    figure.subplots_adjust(left=0.30, right=0.95, top=0.82, bottom=0.14)

    centers = list(range(len(rows)))
    height = 0.21
    offsets = {"vendor_tok_s": -height, "m1_tok_s": 0.0, "v7_tok_s": height}
    series = (
        ("vendor_tok_s", "MetaX vendor", COLORS["vendor"]),
        ("m1_tok_s", "MXFlashAttn M1", COLORS["m1"]),
        ("v7_tok_s", "Project v7", COLORS["v7"]),
    )

    for key, label, color in series:
        positions = [center + offsets[key] for center in centers]
        values = [row[key] for row in rows]
        bars = axis.barh(positions, values, height=height * 0.86, color=color, label=label)
        for bar, value in zip(bars, values):
            axis.text(
                value + 18,
                bar.get_y() + bar.get_height() / 2,
                f"{value:,.0f}",
                va="center",
                ha="left",
                fontsize=9,
                color="#24292F",
            )

    labels = [row["label"].replace(" | ", "\n") for row in rows]
    axis.set_yticks(centers, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 1740)
    axis.set_xlabel("Generated tokens per second (higher is better)")
    axis.set_title("Long-decode throughput | real vLLM 0.17.0 runs", loc="left", fontsize=17, pad=18)
    axis.text(
        0,
        1.03,
        "MetaX C500 64 GiB | 1024 generated tokens | prefix caching disabled",
        transform=axis.transAxes,
        fontsize=10,
        color="#4B5563",
    )
    axis.xaxis.grid(True, color="#D9DEE3", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=10)
    axis.legend(loc="lower right", ncols=3, frameon=False)

    m1_vs_v7 = [row["m1_tok_s"] / row["v7_tok_s"] for row in rows]
    m1_vendor_share = [
        row["m1_tok_s"] / row["vendor_tok_s"] * 100 for row in rows
    ]
    footer = (
        f"Across these four cases: M1 is {min(m1_vs_v7):.2f}x-{max(m1_vs_v7):.2f}x vs project v7, "
        f"and reaches {min(m1_vendor_share):.1f}%-{max(m1_vendor_share):.1f}% of MetaX vendor throughput. "
        f"Measured {result['measured_on']} | source code {result['code_commit']}."
    )
    figure.text(0.30, 0.035, footer, ha="left", fontsize=9, color="#41484F", wrap=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def render_vllm028_delta_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["e2e_matrix_vllm028"]
    figure, axis = plt.subplots(figsize=(11.5, 6.3))
    figure.subplots_adjust(left=0.11, right=0.97, top=0.79, bottom=0.19)
    batches = sorted(
        {
            point["batch"]
            for series in result["series"]
            for point in series["points"]
        }
    )
    series_styles = (
        ("Short KV | prompt ~20, decode 64", COLORS["short"], "o"),
        ("Medium KV | prompt ~480, decode 64", COLORS["medium"], "s"),
        ("Long KV | prompt ~960, decode 512", COLORS["long"], "D"),
    )
    for label, color, marker in series_styles:
        series = next(item for item in result["series"] if item["label"] == label)
        values = {point["batch"]: point["delta_pct"] for point in series["points"]}
        axis.plot(
            batches,
            [values[batch] for batch in batches],
            color=color,
            marker=marker,
            linewidth=2.2,
            markersize=6.5,
            label=label,
        )

    axis.axhline(0, color="#20262D", linewidth=1.2)
    axis.fill_between(batches, 0, -55, color="#F4F6F8", zorder=0)
    axis.set_xscale("log", base=2)
    axis.set_xticks(batches, [str(batch) for batch in batches])
    axis.set_ylim(-55, 31)
    axis.set_xlabel("Batch size")
    axis.set_ylabel("M1-UM2 throughput vs MetaX vendor (%)")
    axis.set_title("vLLM 0.28.0: the result depends on KV length and batch", loc="left", fontsize=16, pad=18)
    axis.text(
        0,
        1.035,
        "Qwen3-8B | C500 64 GiB | positive = M1 faster | reported matrix, not a calibrated dispatch policy",
        transform=axis.transAxes,
        fontsize=9.5,
        color="#4B5563",
    )
    axis.text(
        0.01,
        -0.25,
        "Short-KV runs have material variance; the batch=4 long-KV point is an observed "
        "outlier, not a general crossover.",
        transform=axis.transAxes,
        fontsize=9,
        color="#41484F",
    )
    axis.yaxis.grid(True, color="#D9DEE3", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower left", ncols=1, frameon=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def render_mma_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["mma_operator_recheck"]
    values = [
        ("MetaX vendor", result["vendor_median_ms"] * 1000, COLORS["vendor"]),
        ("MMA split-KV", result["mma_median_ms"] * 1000, COLORS["mma"]),
    ]
    figure, axis = plt.subplots(figsize=(10.5, 4.6))
    figure.subplots_adjust(left=0.25, right=0.94, top=0.76, bottom=0.22)

    labels = [row[0] for row in values]
    latencies = [row[1] for row in values]
    bars = axis.barh(labels, latencies, height=0.42, color=[row[2] for row in values])
    axis.invert_yaxis()
    axis.set_xlim(0, 57)
    axis.set_xlabel("Median attention-kernel latency (microseconds; lower is better)")
    axis.set_title("C500 MMA: one exact operator shape", loc="left", fontsize=16, pad=18)
    axis.text(
        0,
        1.04,
        "Qwen3-4B | FP16 | batch 1 | KV 128 | GQA 4 | head_dim 128 | split 4 | 100 rounds",
        transform=axis.transAxes,
        fontsize=9,
        color="#4B5563",
    )
    axis.xaxis.grid(True, color="#D9DEE3", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=10)
    for bar, value in zip(bars, latencies):
        axis.text(
            value + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f} us",
            va="center",
            fontsize=10,
            color="#24292F",
        )

    reduction = (1 - result["mma_median_ms"] / result["vendor_median_ms"]) * 100
    figure.text(
        0.25,
        0.055,
        f"MMA median latency was {reduction:.1f}% lower for this shape only. "
        "This is not an end-to-end throughput comparison.",
        ha="left",
        fontsize=9,
        color="#41484F",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def render_routing_diagram(output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    figure, axis = plt.subplots(figsize=(12, 5.6))
    figure.subplots_adjust(left=0.025, right=0.975, top=0.85, bottom=0.08)
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 5.4)
    axis.axis("off")
    axis.set_title("MXFlashAttn in the C500 vLLM attention path", loc="left", fontsize=16, pad=12)

    def box(x: float, y: float, width: float, height: float, title: str, detail: str, color: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
        )
        axis.add_patch(patch)
        axis.text(
            x + width / 2,
            y + height * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
        )
        axis.text(
            x + width / 2,
            y + height * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#4B5563",
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#59636E") -> None:
        axis.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.5,
                color=color,
            )
        )

    box(0.25, 2.15, 2.0, 1.05, "vLLM attention", "C500 / MXMACA", "#475569")
    box(2.95, 2.15, 2.35, 1.05, "MXFlashAttn adapter", "registration + shape / layout guards", "#475569")
    arrow(2.25, 2.68, 2.95, 2.68)
    box(6.0, 3.75, 2.45, 1.0, "MMA Split-KV", "FP16 decode | exact profile", COLORS["mma"])
    box(6.0, 2.15, 2.45, 1.0, "M1 Split-KV", "C500 paged decode | eligible shape", COLORS["m1"])
    box(6.0, 0.55, 2.45, 1.0, "MetaX vendor", "Prefill | default | fallback", COLORS["vendor"])
    arrow(5.3, 2.83, 5.75, 4.15, COLORS["mma"])
    arrow(5.3, 2.52, 5.75, 1.05, COLORS["vendor"])
    arrow(7.22, 3.75, 7.22, 3.15, COLORS["m1"])
    arrow(7.22, 2.15, 7.22, 1.55, COLORS["vendor"])
    axis.text(
        7.45,
        3.44,
        "no profile / unsupported / failure",
        ha="left",
        va="center",
        fontsize=8,
        color="#4B5563",
    )
    axis.text(
        7.45,
        1.84,
        "ineligible / disabled / failure",
        ha="left",
        va="center",
        fontsize=8,
        color="#4B5563",
    )
    axis.text(4.75, 3.70, "decode", ha="center", fontsize=8, color="#4B5563")
    axis.text(4.55, 1.25, "prefill / unsupported", ha="center", fontsize=8, color="#4B5563")
    axis.text(
        7.2,
        0.15,
        "Each selected path can emit dispatch evidence; unsupported requests return "
        "to MetaX vendor.",
        ha="center",
        fontsize=9,
        color="#41484F",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the evidence charts used in README files.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("docs/results/readme-data-2026-10-24.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args()

    data = load_data(args.data)
    render_e2e_chart(data, args.output_dir / "readme-vllm017-e2e-2026-10-23.png")
    render_vllm028_delta_chart(data, args.output_dir / "readme-vllm028-delta-2026-10-23.png")
    render_mma_chart(data, args.output_dir / "readme-mma-operator-2026-10-24.png")
    render_routing_diagram(args.output_dir / "readme-runtime-routing.png")
    print(f"README charts written to {args.output_dir}")


if __name__ == "__main__":
    main()
