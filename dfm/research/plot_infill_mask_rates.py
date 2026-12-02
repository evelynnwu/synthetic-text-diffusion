"""Consolidate and plot the saved sequential word-joint and token sweeps."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter


RESEARCH = Path(__file__).resolve().parent
SEQUENTIAL = RESEARCH / "word_joint_mask_sweep" / "temperature_1_sequential_cosine"
TOKEN_SWEEP = RESEARCH / "valid_token_mask_sweep.json"
CHECKPOINT = "cosine_4.5e-4"
TEMPERATURE = 1.0
INK = "#172c41"
MUTED = "#4b5d6e"
GRID = "#e5ebf0"
CAP_COLOR = "#a43950"


@dataclass(frozen=True)
class Measurement:
    mask_rate: float
    perplexity: float
    ratio: float
    ratio_interval: tuple[float, float]
    changed: float
    source: str
    changed_interval: tuple[float, float] | None = None


def read_sequential_sweep():
    path = SEQUENTIAL / "sweep.csv"
    source = path.relative_to(RESEARCH).as_posix()
    with path.open(encoding="utf-8", newline="") as file:
        return [
            Measurement(
                mask_rate=float(row["mask_rate"]),
                perplexity=float(row["dfm_ppl"]),
                ratio=float(row["dfm_ppl_ratio"]),
                ratio_interval=(
                    float(row["dfm_ppl_ratio_lo"]),
                    float(row["dfm_ppl_ratio_hi"]),
                ),
                changed=float(row["changed_token_rate"]),
                source=source,
                changed_interval=(
                    float(row["changed_token_rate_lo"]),
                    float(row["changed_token_rate_hi"]),
                ),
            )
            for row in csv.DictReader(file)
            if row["checkpoint"] == CHECKPOINT
            and float(row["temperature"]) == TEMPERATURE
            and not row["steps"]
        ]


def write_calibration_table(groups, cap):
    with (RESEARCH / "infill_calibration.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "sampler",
                "temperature",
                "requested_mask_rate",
                "dev_blocks",
                "original_masked_ppl",
                "infilled_masked_ppl",
                "masked_ppl_ratio",
                "ppl_ratio_ci95_lo",
                "ppl_ratio_ci95_hi",
                "changed_token_rate",
                "changed_token_rate_ci95_lo",
                "changed_token_rate_ci95_hi",
                "ppl_ratio_limit",
                "point_estimate_below_limit",
                "source",
            )
        )
        for sampler, records, blocks, baseline in groups:
            for row in records:
                writer.writerow(
                    (
                        sampler,
                        TEMPERATURE,
                        row.mask_rate,
                        blocks,
                        baseline,
                        row.perplexity,
                        row.ratio,
                        *row.ratio_interval,
                        row.changed,
                        *(row.changed_interval or ("", "")),
                        cap,
                        row.ratio < cap,
                        row.source,
                    )
                )


def draw_series(axis, records, *, color, marker, label):
    for row in records:
        axis.vlines(
            row.changed, *row.ratio_interval, color=color, alpha=0.38, linewidth=1.0
        )
        if row.changed_interval is not None:
            axis.hlines(
                row.ratio, *row.changed_interval, color=color, alpha=0.38, linewidth=1.0
            )
    axis.plot(
        [row.changed for row in records],
        [row.ratio for row in records],
        color=color,
        marker=marker,
        markersize=4.6,
        linewidth=1.9,
        label=label,
        zorder=3,
    )


def main():
    word_config = json.loads((SEQUENTIAL / "config.json").read_text(encoding="utf-8"))
    standard_path = SEQUENTIAL / "standard_32_percent.json"
    standard_check = json.loads(standard_path.read_text(encoding="utf-8"))
    standard = standard_check["measurement"]
    token = json.loads(TOKEN_SWEEP.read_text(encoding="utf-8"))
    word_checkpoint = word_config["checkpoints"][CHECKPOINT]
    word_baseline = word_checkpoint["original_dfm_ppl"]
    if (
        token["temperature"] != standard["temperature"]
        or token["temperature"] != TEMPERATURE
        or token["checkpoint_sha256"] != word_checkpoint["sha256"]
        or standard_check["checkpoint_sha256"] != word_checkpoint["sha256"]
        or token["probe_mask_rate"] != word_config["probe_mask_rate"]
        or standard_check["probe_mask_rate"] != word_config["probe_mask_rate"]
        or standard_check["original_dfm_masked_ppl"] != word_baseline
        or standard_check["block_offset"] != word_config["block_offset"]
        or standard_check["development_blocks"] != word_config["blocks"]
    ):
        raise ValueError(
            "The saved infill measurements use inconsistent evaluation settings."
        )
    standard_record = Measurement(
        mask_rate=standard["mask_rate"],
        perplexity=standard["dfm_ppl"],
        ratio=standard["dfm_ppl_ratio"],
        ratio_interval=(standard["ratio_lo"], standard["ratio_hi"]),
        changed=standard["changed_token_rate"],
        source=standard_path.relative_to(RESEARCH).as_posix(),
        changed_interval=(standard["changed_lo"], standard["changed_hi"]),
    )
    word = sorted(
        [standard_record, *read_sequential_sweep()], key=lambda row: row.mask_rate
    )
    token_records = [
        Measurement(
            mask_rate=row["requested_mask_rate"],
            perplexity=row["dfm_masked_ppl"],
            ratio=row["dfm_masked_ppl_ratio"],
            ratio_interval=tuple(row["dfm_masked_ppl_ratio_ci95"]),
            changed=row["changed_token_rate"],
            source=TOKEN_SWEEP.name,
        )
        for row in sorted(
            token["candidates"], key=lambda row: row["requested_mask_rate"]
        )
    ]
    cap = token["dfm_masked_ppl_ratio_cap"]
    write_calibration_table(
        (
            (standard["sampler"], word, word_config["blocks"], word_baseline),
            (
                token["sampler"],
                token_records,
                token["development_blocks"],
                token["original_dfm_masked_ppl"],
            ),
        ),
        cap,
    )
    word_color = "#00806e"
    series = (
        (word, "Sequential word-joint infill", word_color, "D"),
        (token_records, f"Token infill · {token['steps']} steps", "#b25421", "o"),
    )

    figure, axis = plt.subplots(figsize=(8.9, 5.75))
    figure.subplots_adjust(left=0.12, right=0.965, bottom=0.22, top=0.75)
    figure.text(
        0.09,
        0.955,
        "Token changes and masked perplexity",
        color=INK,
        weight="bold",
        fontsize=19,
        va="top",
    )
    figure.text(
        0.09,
        0.887,
        f"Temperature {TEMPERATURE:.1f} · same cosine DFM checkpoint · {token['probe_mask_rate']:.0%} probe masking",
        color=MUTED,
        fontsize=10,
        va="top",
    )

    for records, label, color, marker in series:
        draw_series(axis, records, color=color, marker=marker, label=label)
    figure.legend(
        loc="upper left",
        bbox_to_anchor=(0.084, 0.837),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=8.5,
        columnspacing=1.4,
    )

    axis.axhline(cap, color=CAP_COLOR, linestyle="--", linewidth=1.2)
    axis.annotate(
        f"{cap:.2f}× limit",
        (0.99, cap),
        xycoords=("axes fraction", "data"),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        color=CAP_COLOR,
        fontsize=9,
    )
    axis.annotate(
        "Released 32% setting",
        (standard_record.changed, standard_record.ratio),
        xytext=(-13, 52),
        textcoords="offset points",
        ha="right",
        color=word_color,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": word_color, "lw": 0.8},
    )
    axis.set_ylabel("Masked perplexity ratio", color=INK, labelpad=8)
    axis.yaxis.set_major_locator(MultipleLocator(0.1))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}×"))
    axis.set_xlabel("Changed BPE tokens (% of all tokens)", color=INK, labelpad=8)
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.margins(x=0.07, y=0.07)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.tick_params(length=0, pad=5, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)

    figure.text(
        0.09,
        0.090,
        f"Word joint used {word_config['blocks']} dev blocks and token infill used {token['development_blocks']}. "
        "Each sweep uses its own original-text baseline.",
        fontsize=9,
        color=MUTED,
    )
    figure.text(
        0.09,
        0.055,
        "Whiskers show archived 95% block-bootstrap intervals.",
        fontsize=9,
        color=MUTED,
    )
    figure.savefig(
        RESEARCH / "temperature_1_infill_mask_rates.png", dpi=200, facecolor="white"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
