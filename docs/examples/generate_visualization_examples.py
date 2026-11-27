#!/usr/bin/env python3
"""Generate the visualization guide's figures.

From the repository root, run::

    MPLBACKEND=Agg uv run python docs/examples/generate_visualization_examples.py
"""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

from pyspc import SpectraFrame

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "img"
PALETTE = {"Control": "#0072B2", "Treated": "#D55E00"}


def generate_sample_data() -> SpectraFrame:
    """Make balanced synthetic spectra with a reproducible random seed."""
    rng = np.random.default_rng(42)
    wl = np.linspace(400, 1800, 701)
    metadata = pd.DataFrame(
        product(
            ["Day 1", "Day 2"],
            ["A", "B", "C"],
            ["Control", "Treated"],
            [1, 2, 3],
            range(3),
        ),
        columns=["batch", "group", "condition", "concentration", "replicate"],
    )
    spectra = []
    for batch, group, condition, concentration, _ in metadata.itertuples(
        index=False, name=None
    ):
        shift = {"A": 0, "B": 12, "C": -12}[group]
        gain = (1 + 0.12 * concentration) * rng.lognormal(
            mean=-0.5 * 0.22**2, sigma=0.22
        )
        treated = condition == "Treated"
        signal = (
            0.7 * np.exp(-0.5 * ((wl - 620 - shift) / 25) ** 2)
            + (0.9 + 0.35 * treated) * np.exp(-0.5 * ((wl - 1000 - shift) / 38) ** 2)
            + (0.65 - 0.15 * treated) * np.exp(-0.5 * ((wl - 1580 - shift) / 42) ** 2)
        )
        baseline = 0.04 + 0.025 * (batch == "Day 2") + 0.00002 * (wl - 400)
        spectra.append(gain * signal + baseline + rng.normal(0, 0.02, len(wl)))
    metadata["group"] = pd.Categorical(metadata["group"], categories=["A", "B", "C"])
    metadata["condition"] = pd.Categorical(
        metadata["condition"], categories=["Control", "Treated"]
    )
    metadata.index = pd.Index(
        [f"S{i:03d}" for i in range(len(metadata))], name="sample"
    )
    return SpectraFrame(np.array(spectra), wl=wl, data=metadata)


def plot_showcase(sf: SpectraFrame) -> tuple[Figure, np.ndarray]:
    """Draw the guide's opening example before adding explanatory callouts."""
    fig, axes = sf.query("group != 'C'").plot_mean_sd(
        row="batch",
        col="group",
        hue="condition",
        palette={"Control": "#0072B2", "Treated": "#D55E00"},
        hue_styles={"Control": {"linestyle": "--"}, "Treated": {"linewidth": 2.5}},
        linewidth=1.5,
        fill_kws={"alpha": 0.2},
        title_formatter=lambda row_value, col_value: f"{row_value} / Group {col_value}",
        x_breaks=[(1100, 1450)],
        x_breaks_gap=50,
        xtick_major=200,
        xtick_minor=50,
        legend=True,
    )
    fig.set_size_inches(10, 5.5)
    fig.supxlabel(r"Wavenumber / $cm^{-1}$")
    fig.supylabel("Intensity (a.u.)")
    return fig, axes


def annotate_showcase(fig: Figure, axes: np.ndarray) -> None:
    """Add documentation-only callouts in figure coordinates around the grid."""
    accent = "#6941A5"
    fig.set_size_inches(14, 9)
    fig.get_layout_engine().set(rect=(0.21, 0.22, 0.56, 0.56))
    fig.supxlabel(r"Wavenumber / $cm^{-1}$", x=0.46, y=0.17, fontsize=12)
    fig.supylabel("Intensity (a.u.)", x=0.17, y=0.61, fontsize=12)
    fig.text(
        0.025,
        0.95,
        "A SpectraFrame plot, explained",
        fontsize=24,
        weight="bold",
        color="#182B43",
    )
    fig.text(
        0.025,
        0.905,
        "Mean spectra and variability, split by metadata",
        fontsize=14,
        color="#536174",
    )
    fig.canvas.draw()
    # Freeze the measured layout so callouts do not affect subsequent saves.
    fig.set_layout_engine("none")
    fig.legends[0].set_loc("upper left")
    fig.legends[0].set_bbox_to_anchor((0.79, 0.64), transform=fig.transFigure)
    fig.canvas.draw()

    def point(ax: Axes, x: float, y: float) -> tuple[float, float]:
        return tuple(
            fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        )

    def callout(
        x: float,
        y: float,
        title: str,
        detail: str,
        start: tuple[float, float],
        target: tuple[float, float],
    ) -> None:
        fig.text(
            x, y, title, color=accent, fontsize=12.5, weight="bold", family="monospace"
        )
        fig.text(
            x,
            y - 0.027,
            detail,
            color="#344054",
            fontsize=11.5,
            va="top",
            linespacing=1.4,
        )
        fig.add_artist(
            FancyArrowPatch(
                start,
                target,
                transform=fig.transFigure,
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.12",
                mutation_scale=11,
                color=accent,
                linewidth=1.15,
                clip_on=False,
            )
        )

    top_left, top_right = axes[0]
    bottom_left, bottom_right = axes[1]
    title_box = top_right.title.get_window_extent().transformed(
        fig.transFigure.inverted()
    )
    legend_box = (
        fig.legends[0].get_window_extent().transformed(fig.transFigure.inverted())
    )
    left_box = top_left.get_position()
    ribbon = top_left.collections[-1].get_paths()[0].vertices
    ribbon_top = ribbon[ribbon[:, 0] == 1000, 1].max()
    control = top_right.lines[0]
    style_y = np.interp(1592, control.get_xdata(), control.get_ydata())
    callout(
        0.025,
        0.75,
        'row="batch"',
        '+ col="group"\nSplit metadata into panels.',
        (0.185, 0.70),
        (left_box.x0 - 0.005, left_box.y0 + left_box.height / 2),
    )
    callout(
        0.34,
        0.855,
        "title_formatter",
        "Write each panel's title.",
        (0.51, 0.82),
        (title_box.x0 + title_box.width / 2, title_box.y1 + 0.005),
    )
    callout(
        0.025,
        0.53,
        "plot_mean_sd",
        "Mean line + SD ribbon.\nGroups follow row,\ncol and hue.",
        (0.19, 0.49),
        point(top_left, 1000, ribbon_top),
    )
    callout(
        0.79,
        0.75,
        "hue + palette",
        "Color by condition.\nlegend=True: one guide\noutside the grid.",
        (0.86, 0.66),
        (legend_box.x0 + legend_box.width / 2, legend_box.y1),
    )
    callout(
        0.79,
        0.40,
        "hue_styles",
        "Widths and dashes\ncan differ by group.",
        (0.79, 0.35),
        point(top_right, 1592, style_y),
    )
    callout(
        0.27,
        0.085,
        "x_breaks + x_breaks_gap",
        "Omit a range; choose its displayed gap.",
        (0.29, 0.13),
        point(bottom_left, 1275, bottom_left.get_ylim()[0]),
    )
    callout(
        0.64,
        0.085,
        "xtick_major / xtick_minor",
        "Place ticks in original x units.",
        (0.72, 0.13),
        point(bottom_right, 600, bottom_right.get_ylim()[0]),
    )


def plot_categorical_hue(sf: SpectraFrame) -> Figure:
    """Color raw spectra by a categorical metadata column."""
    sample = sf.query("batch == 'Day 1' and group == 'A'")
    fig, ax = sample.plot(hue="condition", palette=PALETTE, linewidth=1, alpha=0.6)
    ax.set(xlabel=r"Wavenumber / $cm^{-1}$", ylabel="Intensity (a.u.)")
    return fig


def plot_continuous_hue(sf: SpectraFrame) -> Figure:
    """Show numeric hue and its colorbar."""
    sample = sf.query("batch == 'Day 1' and group == 'A' and condition == 'Treated'")
    fig, ax = sample.plot(hue="concentration", palette="viridis", linewidth=1.2)
    ax.set(xlabel=r"Wavenumber / $cm^{-1}$", ylabel="Intensity (a.u.)")
    return fig


def plot_facets(sf: SpectraFrame) -> Figure:
    """Keep common hue colors across a rectangular grid of raw spectra."""
    fig, axes = sf.plot(
        row="batch",
        col="group",
        hue="condition",
        linewidth=0.8,
        alpha=0.4,
        sharex=True,
        sharey=True,
    )
    fig.set_size_inches(10, 4.8)
    fig.supxlabel(r"Wavenumber / $cm^{-1}$")
    fig.supylabel("Intensity (a.u.)")
    return fig


def plot_wrapped_facets(sf: SpectraFrame) -> Figure:
    """Wrap three group summaries into two columns."""
    fig, axes = sf.plot_mean_sd(
        col="group",
        col_wrap=2,
        hue="condition",
        title_formatter=lambda row_value, col_value: f"Group {col_value}",
    )
    fig.set_size_inches(8, 5.5)
    fig.supxlabel(r"Wavenumber / $cm^{-1}$")
    fig.supylabel("Intensity (a.u.)")
    return fig


def plot_mean_sd(sf: SpectraFrame) -> Figure:
    """Draw the mean and one standard deviation per treatment."""
    sample = sf.query("batch == 'Day 1' and group == 'A'")
    fig, ax = sample.plot_mean_sd(hue="condition", ddof=0)
    ax.set(xlabel=r"Wavenumber / $cm^{-1}$", ylabel="Intensity (a.u.)")
    return fig


def plot_quantiles(sf: SpectraFrame) -> Figure:
    """Draw the median and interquartile band per treatment."""
    sample = sf.query("batch == 'Day 1' and group == 'A'")
    fig, ax = sample.plot_quantiles(hue="condition", q=(0.25, 0.5, 0.75))
    ax.set(xlabel=r"Wavenumber / $cm^{-1}$", ylabel="Intensity (a.u.)")
    return fig


def save_figure(fig: Figure, name: str, *, svg: bool = False) -> None:
    """Write each figure beside the guide's other image assets."""
    fig.savefig(
        OUTPUT_DIR / f"visualization-{name}.png", bbox_inches="tight", pad_inches=0.15
    )
    if svg:
        fig.savefig(
            OUTPUT_DIR / f"visualization-{name}.svg",
            bbox_inches="tight",
            pad_inches=0.15,
            metadata={"Date": None},
        )
    plt.close(fig)
    print(f"Generated visualization-{name}")


def main() -> None:
    """Regenerate every figure referenced by the visualization guide."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Use local plotting defaults and stable SVG IDs without changing import-time state.
    with plt.style.context("default"), plt.rc_context(
        {
            "figure.figsize": (7.5, 3.5),
            "figure.constrained_layout.use": True,
            "figure.dpi": 100,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "pyspc-visualization",
        }
    ):
        sf = generate_sample_data()
        fig, axes = plot_showcase(sf)
        annotate_showcase(fig, axes)
        save_figure(fig, "showcase", svg=True)
        examples = (
            ("categorical-hue", plot_categorical_hue),
            ("continuous-hue", plot_continuous_hue),
            ("facets", plot_facets),
            ("wrapped-facets", plot_wrapped_facets),
            ("mean-sd", plot_mean_sd),
            ("quantiles", plot_quantiles),
        )
        for name, draw in examples:
            fig = draw(sf)
            save_figure(fig, name)


if __name__ == "__main__":
    main()
