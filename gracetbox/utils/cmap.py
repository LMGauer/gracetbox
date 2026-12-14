"""Colormaps used in the maps and their conversion to GMT CPT files."""

import os

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..config import cache_dir

narrow_cdict = {
    "red": (
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.4, 0.0, 0.0),
        (0.5, 1.0, 1.0),
        (0.6, 1.0, 1.0),
        (0.9, 1.0, 1.0),
        (1.0, 0.65, 0.65),
    ),
    "green": (
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.4, 1.0, 1.0),
        (0.5, 1.0, 1.0),
        (0.6, 1.0, 1.0),
        (0.9, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    "blue": (
        (0.0, 0.65, 0.65),
        (0.1, 1.0, 1.0),
        (0.4, 1.0, 1.0),
        (0.5, 1.0, 1.0),
        (0.6, 0.0, 0.0),
        (0.9, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
}
narrow_cmap = LinearSegmentedColormap(
    "narrow_cmap", segmentdata=narrow_cdict, N=256
).with_extremes(bad=(0.5, 0.5, 0.5), under=(0.0, 0.0, 0.53), over=(0.65, 0.16, 0.16))

large_cdict = {
    "red": (
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.3, 0.0, 0.0),
        (0.4, 0.78, 0.78),
        (0.5, 1.0, 1.0),
        (0.6, 1.0, 1.0),
        (0.7, 1.0, 1.0),
        (0.9, 1.0, 1.0),
        (1.0, 0.5, 0.5),
    ),
    "green": (
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.3, 1.0, 1.0),
        (0.4, 1.0, 1.0),
        (0.5, 1.0, 1.0),
        (0.6, 1.0, 1.0),
        (0.7, 1.0, 1.0),
        (0.9, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    "blue": (
        (0.0, 0.5, 0.5),
        (0.1, 1.0, 1.0),
        (0.3, 1.0, 1.0),
        (0.4, 1.0, 1.0),
        (0.5, 1.0, 1.0),
        (0.6, 0.59, 0.59),
        (0.7, 0.0, 0.0),
        (0.9, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
}
large_cmap = LinearSegmentedColormap(
    "large_cmap", segmentdata=large_cdict
).with_extremes(bad=(0.5, 0.5, 0.5), under=(0.0, 0.0, 0.5), over=(0.5, 0.0, 0.0))


def cmap2cpt_linear(cmap: mpl.colormaps, vmin: float = 0.0, vmax: float = 1.0) -> str:
    """Write a Matplotlib colormap to a GMT ``.cpt`` colour-palette file.

    The colormap is sampled at 256 points linearly rescaled to the
    ``[vmin, vmax]`` range, and its under/over/bad colours are written as the
    ``B``/``F``/``N`` entries. The file is created in the package cache
    directory.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap
        Colormap to export.
    vmin : float, optional
        Data value mapped to the start of the colormap. Default is ``0.0``.
    vmax : float, optional
        Data value mapped to the end of the colormap. Default is ``1.0``.

    Returns
    -------
    str
        Path of the written ``.cpt`` file.
    """
    cmap_filename = os.path.join(cache_dir, f"{cmap.name}_{vmin}_{vmax}.cpt")

    values_array = np.linspace(0, 1, 256)
    colors_values = cmap(values_array)

    def f_resample(x):
        return x * (vmax - vmin) + vmin

    cpt_str = ""
    for i in range(1, values_array.shape[0]):
        v1 = f_resample(values_array[i - 1])
        r1, g1, b1, _ = colors_values[i - 1]
        v2 = f_resample(values_array[i])
        r2, g2, b2, _ = colors_values[i]
        cpt_str += f"{v1}\t{r1 * 255}\t{g1 * 255}\t{b1 * 255}\t{v2}\t{r2 * 255}\t{g2 * 255}\t{b2 * 255}\n"

    r, g, b, _ = cmap.get_under()
    cpt_str += f"B\t{r * 255}\t{g * 255}\t{b * 255}\n"
    r, g, b, _ = cmap.get_over()
    cpt_str += f"F\t{r * 255}\t{g * 255}\t{b * 255}\n"
    r, g, b, _ = cmap.get_bad()
    cpt_str += f"N\t{r * 255}\t{g * 255}\t{b * 255}\n"

    with open(cmap_filename, "w") as f:
        f.write(cpt_str)

    return cmap_filename


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    print(narrow_cmap.name)

    def plot_linearmap(cdict):
        """Plot the R, G and B channels of the colormap built from ``cdict``.

        Parameters
        ----------
        cdict : dict
            Segment-data dictionary passed to
            :class:`matplotlib.colors.LinearSegmentedColormap`.

        Returns
        -------
        None
        """
        newcmp = LinearSegmentedColormap("testCmap", segmentdata=cdict, N=256)
        rgba = newcmp(np.linspace(0, 1, 256))
        _, ax = plt.subplots(figsize=(4, 3), layout="constrained")
        col = ["r", "g", "b"]
        for xx in [0.25, 0.5, 0.75]:
            ax.axvline(xx, color="0.7", linestyle="--")
        for i in range(3):
            ax.plot(np.arange(256) / 256, rgba[:, i], color=col[i])
        ax.set_xlabel("index")
        ax.set_ylabel("RGB")
        plt.show()

    def plot_examples(colormaps):
        """Plot random data with each of the given colormaps."""
        np.random.seed(19680801)
        data = np.random.randn(30, 30)
        n = len(colormaps)
        fig, axs = plt.subplots(
            1, n, figsize=(n * 2 + 2, 3), layout="constrained", squeeze=False
        )
        for [ax, cmap] in zip(axs.flat, colormaps, strict=False):
            psm = ax.pcolormesh(data, cmap=cmap, rasterized=True, vmin=-4, vmax=4)
            fig.colorbar(psm, ax=ax)
        plt.show()

    plot_linearmap(narrow_cdict)
    plot_linearmap(large_cdict)
    plot_examples([narrow_cmap, large_cmap])
