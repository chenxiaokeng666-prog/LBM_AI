"""Generic plot helpers. matplotlib is an optional dependency, imported lazily
with the headless Agg backend by _pyplot() (only needed with --plot)."""

import numpy as np

_plt = None


def _pyplot():
    """Lazily import matplotlib.pyplot with the headless Agg backend, once per process."""
    global _plt
    if _plt is None:
        import matplotlib
        matplotlib.use("Agg")  # headless: save files instead of showing a window
        import matplotlib.pyplot as plt
        _plt = plt
    return _plt


def save_heatmap(field, path, title, label, cmap="viridis", vlim=None):
    """Save a cell-colored PNG of a (ny, nx) field, optionally with symmetric
    color limits +/- vlim (vlim=None keeps matplotlib's auto-scaling)."""
    plt = _pyplot()

    field = np.asarray(field)
    ny, nx = field.shape
    fig, ax = plt.subplots(figsize=(6, 5))
    mesh = ax.pcolormesh(
        np.arange(nx + 1) - 0.5,
        np.arange(ny + 1) - 0.5,
        field,
        shading="flat",
        cmap=cmap,
        **({"vmin": -vlim, "vmax": vlim} if vlim is not None else {}),  # symmetric limits shared across frames
    )
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set(title=title, xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=800, bbox_inches="tight")
    plt.close(fig)


def save_profile(y_values, x_values, path, title, xlabel, ylabel, ref_x=None, ref_label=None):
    """Save a line-plot PNG of x_values against y_values (e.g. a centerline
    profile); ref_x optionally overlays a reference curve of the same y grid,
    drawn dashed with a legend when ref_label is given."""
    plt = _pyplot()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x_values, y_values, "o-", label="simulated")
    if ref_x is not None:  # optional analytic/reference curve on the same y grid
        ax.plot(ref_x, y_values, "--", label=ref_label)
        ax.legend()  # distinguish the two curves whenever a reference is shown
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_history(history, keys, path, title, xlabel="step"):
    """Save a PNG plotting the given diagnostic keys of a history (list of row dicts) vs step."""
    plt = _pyplot()

    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in keys:
        ax.plot(steps, [row[key] for row in history], label=key)
    ax.set(title=title, xlabel=xlabel, ylabel="")
    ax.legend()
    ax.grid(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
