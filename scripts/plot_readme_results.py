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

TEXT = {
    "primary": "#20262D",
    "secondary": "#4B5563",
    "grid": "#D9DEE3",
}


def load_data(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"unsupported chart-data schema in {path}")
    return data


def add_header(figure, title: str, subtitle: str, *, left: float = 0.07) -> None:
    figure.text(
        left,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=18,
        weight="bold",
        color=TEXT["primary"],
    )
    figure.text(
        left,
        0.902,
        subtitle,
        ha="left",
        va="top",
        fontsize=10,
        color=TEXT["secondary"],
    )


def add_footer(
    figure,
    lines: tuple[str, ...],
    *,
    left: float = 0.07,
    bottom: float = 0.028,
) -> None:
    figure.text(
        left,
        bottom,
        "\n".join(lines),
        ha="left",
        va="bottom",
        fontsize=9,
        linespacing=1.45,
        color="#41484F",
    )


def render_e2e_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["e2e_recheck_vllm017"]
    rows = result["rows"]
    figure, axis = plt.subplots(figsize=(12, 7.2))
    figure.subplots_adjust(left=0.25, right=0.95, top=0.76, bottom=0.17)
    add_header(
        figure,
        "Long-decode throughput in real vLLM 0.17.0 runs",
        "MetaX C500 64 GiB | 1024 generated tokens per request | prefix caching disabled",
    )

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
    max_value = max(row[key] for row in rows for key, _, _ in series)
    axis.set_xlim(0, max_value * 1.17)
    axis.set_xlabel("Generated tokens per second (higher is better)")
    axis.xaxis.grid(True, color=TEXT["grid"], linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=10)
    handles, legend_labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper left",
        bbox_to_anchor=(0.245, 0.842),
        ncols=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1.8,
        columnspacing=1.8,
    )

    m1_vs_v7 = [row["m1_tok_s"] / row["v7_tok_s"] for row in rows]
    m1_vendor_share = [
        row["m1_tok_s"] / row["vendor_tok_s"] * 100 for row in rows
    ]
    add_footer(
        figure,
        (
            f"Across these four cases: M1 is {min(m1_vs_v7):.2f}x-{max(m1_vs_v7):.2f}x vs project v7 "
            f"and reaches {min(m1_vendor_share):.1f}%-{max(m1_vendor_share):.1f}% "
            "of MetaX vendor throughput.",
            f"Measured {result['measured_on']} | source commit {result['code_commit']} | "
            "v7 is the project's historical in-house baseline.",
        ),
        left=0.25,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white", bbox_inches=None)
    plt.close(figure)


def render_vllm028_delta_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["e2e_matrix_vllm028"]
    figure, axis = plt.subplots(figsize=(12, 7.3))
    figure.subplots_adjust(left=0.105, right=0.97, top=0.73, bottom=0.18)
    add_header(
        figure,
        "vLLM 0.28.0 workload matrix: M1-UM2 vs MetaX vendor",
        "Qwen3-8B | MetaX C500 64 GiB | positive values mean higher M1 throughput",
    )
    batches = sorted(
        {
            point["batch"]
            for series in result["series"]
            for point in series["points"]
        }
    )
    series_styles = (
        ("Short KV | prompt ~20, decode 64", "Short KV (~20 + 64 decode)", COLORS["short"], "o"),
        ("Medium KV | prompt ~480, decode 64", "Medium KV (~480 + 64 decode)", COLORS["medium"], "s"),
        ("Long KV | prompt ~960, decode 512", "Long KV (~960 + 512 decode)", COLORS["long"], "D"),
    )
    for source_label, display_label, color, marker in series_styles:
        series = next(item for item in result["series"] if item["label"] == source_label)
        values = {point["batch"]: point["delta_pct"] for point in series["points"]}
        axis.plot(
            batches,
            [values[batch] for batch in batches],
            color=color,
            marker=marker,
            linewidth=2.2,
            markersize=6.5,
            label=display_label,
        )

    axis.axhline(0, color="#20262D", linewidth=1.2)
    axis.axhspan(-55, 0, color="#F4F6F8", zorder=0)
    axis.axhspan(0, 31, color="#F1F8F5", zorder=0)
    axis.set_xscale("log", base=2)
    axis.set_xticks(batches, [str(batch) for batch in batches])
    axis.set_ylim(-55, 31)
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Throughput difference vs vendor (%)")
    handles, legend_labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper left",
        bbox_to_anchor=(0.10, 0.835),
        ncols=3,
        frameon=False,
        fontsize=9,
        handlelength=2.2,
        columnspacing=1.4,
    )
    axis.annotate(
        "+22.7% observed point",
        xy=(4, 22.7),
        xytext=(5.4, 26.2),
        fontsize=8.5,
        color=COLORS["long"],
        arrowprops={"arrowstyle": "-", "color": COLORS["long"], "linewidth": 1.0},
    )
    axis.yaxis.grid(True, color=TEXT["grid"], linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    add_footer(
        figure,
        (
            "Short-KV measurements show material variance; the +22.7% long-KV point is one observation, "
            "not a calibrated crossover.",
            "This matrix reports one model and software stack; it is used to expose "
            "the current performance boundary.",
        ),
        left=0.105,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white", bbox_inches=None)
    plt.close(figure)


def render_mma_chart(data: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    result = data["mma_operator_recheck"]
    values = [
        ("MetaX vendor", result["vendor_median_ms"] * 1000, COLORS["vendor"]),
        ("MMA split-KV", result["mma_median_ms"] * 1000, COLORS["mma"]),
    ]
    figure, axis = plt.subplots(figsize=(10.5, 5.4))
    figure.subplots_adjust(left=0.23, right=0.94, top=0.67, bottom=0.21)
    add_header(
        figure,
        "C500 MMA latency on one exact operator shape",
        "Qwen3-4B | FP16 | batch 1 | KV 128 | 32 Q heads / 8 KV heads | GQA 4 | split 4 | 100 rounds",
    )

    labels = [row[0] for row in values]
    latencies = [row[1] for row in values]
    bars = axis.barh(labels, latencies, height=0.42, color=[row[2] for row in values])
    axis.invert_yaxis()
    axis.set_xlim(0, max(latencies) * 1.23)
    axis.set_xlabel("Median attention-kernel latency (microseconds; lower is better)")
    axis.xaxis.grid(True, color=TEXT["grid"], linewidth=0.8)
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
    add_footer(
        figure,
        (
            f"MMA median latency was {reduction:.1f}% lower at this exact shape.",
            "Operator-level comparison; end-to-end request throughput is reported separately.",
        ),
        left=0.23,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white", bbox_inches=None)
    plt.close(figure)


def render_routing_diagram(output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    figure, axis = plt.subplots(figsize=(12.5, 6.3))
    figure.subplots_adjust(left=0.025, right=0.975, top=0.80, bottom=0.10)
    add_header(
        figure,
        "MXFlashAttn in the C500 vLLM attention path",
        "Shape-aware routing makes candidate execution attributable and preserves a working vendor fallback.",
        left=0.05,
    )
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 6)
    axis.axis("off")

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
            fontsize=10.5,
            weight="bold",
        )
        axis.text(
            x + width / 2,
            y + height * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=8.3,
            linespacing=1.25,
            color=TEXT["secondary"],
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

    box(0.25, 2.45, 2.0, 1.05, "vLLM attention", "C500 / MXMACA\nrequest", "#475569")
    box(
        2.85,
        2.45,
        2.65,
        1.05,
        "MXFlashAttn adapter",
        "registration + layout guards\ndispatch evidence",
        "#475569",
    )
    box(
        6.1,
        2.45,
        2.15,
        1.05,
        "Dispatch router",
        "phase + shape + profile\ncandidate selection",
        "#475569",
    )
    arrow(2.25, 2.98, 2.85, 2.98)
    arrow(5.50, 2.98, 6.10, 2.98)

    output_x = 9.95
    box(output_x, 4.25, 2.85, 1.05, "MMA Split-KV", "FP16 decode\nexact calibrated profile", COLORS["mma"])
    box(output_x, 2.45, 2.85, 1.05, "M1 Split-KV", "FP16 / BF16\neligible paged decode", COLORS["m1"])
    box(
        output_x,
        0.65,
        2.85,
        1.05,
        "MetaX vendor",
        "prefill + default path\nunsupported / failed candidate",
        COLORS["vendor"],
    )

    branch_x = 8.85
    axis.plot([8.25, branch_x], [2.98, 2.98], color="#59636E", linewidth=1.5)
    axis.plot([branch_x, branch_x], [1.18, 4.78], color="#59636E", linewidth=1.5)
    arrow(branch_x, 4.78, output_x, 4.78, COLORS["mma"])
    arrow(branch_x, 2.98, output_x, 2.98, COLORS["m1"])
    arrow(branch_x, 1.18, output_x, 1.18, COLORS["vendor"])

    label_x = (branch_x + output_x) / 2
    for y, label, color in (
        (4.78, "exact profile", COLORS["mma"]),
        (2.98, "eligible decode", COLORS["m1"]),
        (1.18, "prefill / fallback", COLORS["vendor"]),
    ):
        axis.text(
            label_x,
            y + 0.28,
            label,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=color,
        )

    add_footer(
        figure,
        (
            "Candidate paths emit dispatch records; every unhandled request returns to MetaX vendor.",
        ),
        left=0.05,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white", bbox_inches=None)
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
