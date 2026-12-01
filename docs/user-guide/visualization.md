# Visualization

Use `SpectraFrame.plot()` for individual spectra, `plot_mean_sd()` for means and
SD bands, and `plot_quantiles()` for medians and quantile bands. Examples assume
`sf`, `np`, `pd`, and `plt` are available; replace metadata names with your own.

## Combine facets, ribbons, styles, and axis breaks

[![Annotated plot showing row and column facets, mean and SD ribbons, custom titles, categorical colors, group line styles, an outside legend, x-axis breaks, and tick spacing.](../img/visualization-showcase.svg)](../img/visualization-showcase.svg)

Click the figure to enlarge it. The plotting code below produces the grid;
the explanatory arrows are added separately in the
[illustration script](../examples/generate_visualization_examples.py).

```python
fig, axes = sf.query("group != 'C'").plot_mean_sd(
    row="batch", col="group", hue="condition",
    palette={"Control": "#0072B2", "Treated": "#D55E00"},
    hue_styles={"Control": {"linestyle": "--"}, "Treated": {"linewidth": 2.5}},
    linewidth=1.5,
    fill_kws={"alpha": 0.2},
    title_formatter=lambda row_value, col_value: f"{row_value} / Group {col_value}",
    x_breaks=[(1100, 1450)], x_breaks_gap=50,
    xtick_major=200, xtick_minor=50,
    legend=True,
)
fig.set_size_inches(10, 5.5)
fig.supxlabel(r"Wavenumber / $cm^{-1}$")
fig.supylabel("Intensity (a.u.)")
```

The same plots are available for matrices through
[`plot_spectra`](../api-plotting.md#pyspc.plotting.plot_spectra).

## Plot spectra and change colors

```python
fig, ax = sf.plot(color="black", linewidth=0.8, alpha=0.4)
```

`plot()` draws one line per spectrum without aggregation. Use categorical `hue`
for a legend and numeric `hue` for a continuous colorbar:

```python
fig, ax = sf.plot(
    hue="condition", palette={"Control": "#0072B2", "Treated": "#D55E00"},
    linewidth=1, alpha=0.6,
)
```

![Spectra colored by condition.](../img/visualization-categorical-hue.png)

```python
fig, ax = sf.plot(hue="concentration", palette="viridis", linewidth=1.2)
```

![Spectra colored by concentration, with a continuous colorbar.](../img/visualization-continuous-hue.png)

| To change… | Use… |
| --- | --- |
| Category colors | `palette={category: color, ...}` or a color list |
| Continuous colors | A colormap name such as `palette="viridis"` |
| Default colors | Omit `palette` |
| Numeric IDs treated as categories | `color_type="discrete"` |
| Legend or colorbar visibility | `legend=False` to hide either guide |

## Create facets or wrap columns

```python
fig, axes = sf.plot(row="batch", col="group", hue="condition", linewidth=0.8, alpha=0.4)
```

![Spectra split into batch rows and group columns.](../img/visualization-facets.png)

Use `col_wrap` for a compact layout and `title_formatter` for custom panel titles:

```python
fig, axes = sf.plot_mean_sd(
    col="group", col_wrap=2, hue="condition",
    title_formatter=lambda row_value, col_value: f"Group {col_value}",
)
```

![Three group summaries wrapped into two columns.](../img/visualization-wrapped-facets.png)

- `col_wrap` requires `col` and cannot be combined with `row`; padding panels are hidden.
- `sharex` and `sharey` accept `True` (default), `False`, `"row"`, or `"col"`.
- Facets share one hue legend or colorbar and consistent colors across panels.
- `title_formatter(row_value, col_value)` receives `None` for an unused dimension
  and `pd.NA` for missing membership. It is called only for real facets.

## Plot group summaries

```python
fig, ax = sf.plot_mean_sd(hue="condition", ddof=0)
```

![Condition means with one-standard-deviation bands.](../img/visualization-mean-sd.png)

```python
fig, ax = sf.plot_quantiles(hue="condition", q=(0.25, 0.5, 0.75))
```

![Condition medians with interquartile bands.](../img/visualization-quantiles.png)

| To change… | Use… |
| --- | --- |
| SD divisor | `ddof=0` (default) or `ddof=1` for N − 1 |
| Quantile band and line | `q=(lower, central, upper)`, e.g. `(0.1, 0.5, 0.9)` |
| Additional grouping | `groupby="concentration"` or a list of metadata columns |
| NaN handling | `ignore_na=True` to exclude missing intensities |

Summaries aggregate across spectra at each wavelength. Groups include all supplied
`row`, `col`, and `hue` roles **plus** `groupby`; without grouping, all spectra
form one summary. Numeric hue also defines groups. An SD band describes spread,
not uncertainty in the mean.

For a custom ribbon, return **absolute lower, central, upper** values as three
rows, with one column per wavelength:

```python
def mean_range(spectra):
    return np.stack((spectra.min(axis=0), spectra.mean(axis=0), spectra.max(axis=0)))

fig, ax = sf.plot_aggregate_with_ribbon(mean_range, hue="condition")
```

## Change line styles and ribbon appearance

Global line properties apply to every spectrum. `hue_styles` overrides selected
properties for discrete hue groups; the legend reflects those overrides:

```python
fig, ax = sf.plot_mean_sd(
    hue="condition", linewidth=1, linestyle="-",
    hue_styles={
        "Control": {"linestyle": "--", "alpha": 0.7},
        "Treated": {"linewidth": 2.5},
    },
    fill_kws={"alpha": 0.15},
)
```

`hue_styles` accepts `linewidth`/`lw`, `linestyle`/`ls`, and `alpha`. Unspecified
properties retain global settings; colors come from `palette`. `fill_kws` styles
ribbons independently of lines. For precomputed ribbons, pass `ymin` and `ymax`
to `sf.plot()`: both are absolute bounds with the same shape as `sf.spc`.

## Break the x axis or change tick spacing

```python
fig, ax = sf.plot_mean_sd(
    hue="condition",
    x_breaks=[(1100, 1450)], x_breaks_gap=50,
    xtick_major=200, xtick_minor=50,
)
ax.set_xlabel(r"Wavenumber / $cm^{-1}$")
```

- `x_breaks` lists intervals to **omit**, with `lower < upper`; intervals must not overlap or touch.
- `x_breaks_gap` is a width in original x units. Its default is one minor-tick
  interval when configured, otherwise half a major-tick interval.
- Tick spacing also works without breaks. Use `symmetric=True` for y limits symmetric about zero.

!!! warning "Apply breaks last"
    Breaks support linear x axes with lines and ribbons. Adding artists,
    changing limits, or panning/zooming can leave clipping and ticks out of date;
    reapply [`break_xaxis`](../api-plotting.md#pyspc.plotting.break_xaxis) afterward.
    An empty break list does not undo existing breaks. See the API for limitations.

## Set labels, size, and save

```python
fig, ax = sf.plot_mean_sd(hue="condition")
fig.set_size_inches(8, 4)
ax.set(xlabel=r"Wavenumber / $cm^{-1}$", ylabel="Intensity (a.u.)")
fig.savefig("condition-means.png", dpi=200, bbox_inches="tight")
```

Without facets, the returned `ax` is one Matplotlib `Axes`. With `row` or `col`,
`axes` is a **2D array**: use `axes.flat` and skip hidden padding panels. Colorbar
axes are not included. Resize via `fig`; do not pass `figsize` as a line property.

To use a pre-created axis:

```python
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
sf.plot_mean_sd(ax=ax, hue="condition")
```

`ax=` retains existing artists but cannot be combined with faceting. Figure or
axes-grid input and reuse of faceted layouts are not supported yet.

## Control membership and ordering

- Pass a metadata name, `"index"`, or a vector to `row`, `col`, or `hue`.
  Vectors align by position, not index labels; a Series name labels its role.
- To choose category order, use a pandas categorical with the desired `categories`.
  Unused categories are omitted; empty row/column combinations remain visible.
- Missing membership becomes a "Missing" facet; missing hue is gray and retains
  global line styles. A literal `"Missing"` category remains distinct.

See the [SpectraFrame API](../api-spectraframe.md) and
[Plotting API](../api-plotting.md) for all parameters.
