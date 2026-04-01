import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature


from myfunctions import SpectralMethod, figures_dir, to_numpy, calculate_alpha, compute_spectrum, red_noise_spectrum_at_freqs, significance_threshold

def create_circle():
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    return circle

def modify_map(ax, grid = True, gridlabel=True):
    circle = create_circle()
    ax.set_extent([-180, 180, -90, -50], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, zorder=1, color = 'grey')
    # ax.add_feature(cfeature.COASTLINE, linewidth = 0.5)
    ax.add_feature(cfeature.OCEAN, alpha = 0.15)
    ax.set_boundary(circle, transform=ax.transAxes)
    # ax.spines['geo'].set_linewidth(0.5)
    ax.spines['geo'].set_edgecolor(None)
    if grid:
        ax.gridlines(draw_labels=gridlabel, 
                     ylocs=np.linspace(-90, 90, 7), 
                     color = 'grey', linestyle = '-.', linewidth = 0.5, alpha = 0.8)

def plot_map(da, **kwargs):
    proj = ccrs.Robinson()
    fig = plt.figure(figsize=(12, 4))
    ax = plt.axes(projection=proj)
    da.plot(ax=ax, transform=ccrs.PlateCarree(), **kwargs)
    ax.coastlines()
    return fig, ax


def plot_spectrum(
    da,
    plot_title: str,
    method: SpectralMethod = "fft",
) -> None:
    """
    Save a power-spectrum plot with red-noise confidence bounds.

    Parameters
    ----------
    da         : xarray DataArray or array-like — the time series
    plot_title : used as the figure title and output filename stem
    method     : "fft" or "welch"
    """
    out_dir = figures_dir(method)
    out_dir.mkdir(parents=True, exist_ok=True)

    values = to_numpy(da)
    alpha  = calculate_alpha(values)
    spec   = compute_spectrum(values, method=method)

    rspec      = red_noise_spectrum_at_freqs(spec.freqs, alpha)
    rspec_norm = rspec / rspec.sum()
    spec99     = significance_threshold(rspec_norm, 0.99, dof_signal=spec.dof_signal)
    spec90     = significance_threshold(rspec_norm, 0.90, dof_signal=spec.dof_signal)

    # Mask out the DC bin for plotting
    mask = np.isfinite(spec.periods)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlabel("Period (years)", fontsize=11)
    ax.set_ylabel("Normalised Power", fontsize=11)
    method_label = "Welch" if method == "welch" else "FFT"
    ax.set_title(f"{plot_title}  [{method_label}]", fontsize=12)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))

    finite_periods = spec.periods[mask & (spec.periods > 1)]
    if finite_periods.size:
        ax.set_xlim(finite_periods.min(), finite_periods.max())

    ax.plot(spec.periods[mask], spec.power[mask],    "-k",  lw=1.5, label="data")
    ax.plot(spec.periods[mask], rspec_norm[mask],    "-",   lw=1.2, label="red-noise fit",   color="red")
    ax.plot(spec.periods[mask], spec99[mask],        "--",  lw=1.0, label="99 % confidence", color="steelblue")
    ax.plot(spec.periods[mask], spec90[mask],        "-.",  lw=1.0, label="90 % confidence", color="orange")

    ax.legend(
        bbox_to_anchor=(0.0, -0.02, 1.0, 0.102),
        loc="lower left",
        frameon=False,
        ncols=4,
        mode="expand",
        borderaxespad=0.0,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{plot_title}.png", dpi=300)
    plt.close(fig)
