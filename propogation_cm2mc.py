import xarray as xr
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from myfunctions import connect_dask_cluster, openpickle, ispickleexists, savepickle

import cmocean

def calculate_dx_ytrans(ds):
    from pyproj import Geod
    g = Geod(ellps='sphere')
    lon1 = ds.geolon_c
    lon0 = ds.geolon_c.reindex(xu_ocean=ds.xu_ocean.roll(xu_ocean=1).values)
    lat1 = ds.geolat_c
    lat0 = ds.geolat_c.reindex(xu_ocean=ds.xu_ocean.roll(xu_ocean=1).values)
    _, _, dx = g.inv(lon1, lat1, lon0, lat0)
    o_dims = ds.ty_trans.isel(time=0, st_ocean=0, drop=True).dims
    dx = xr.DataArray(dx, dims=o_dims, coords={o_dims[0]: ds[o_dims[0]], o_dims[1]: ds[o_dims[1]]})
    return dx

def get_AL_mask(ds, follow_var='ty_trans',i=1):
    from scipy import ndimage
    ds_sliced = ds[follow_var].isel(time=0, st_ocean=0, drop=True)
    ds_ALbox = ds_sliced.isel(xt_ocean = slice(61, 102))
    ds_ALbox[0:10,12] = np.nan
    ALbox = xr.where(ds_ALbox > -1000, 1, 0)
    s = ndimage.generate_binary_structure(2,1)
    labeled_image, num_features = ndimage.label(ALbox, structure = s)
    mask = np.zeros_like(labeled_image)
    mask[labeled_image == i] = 1
    da_masked = xr.DataArray(mask, dims = ALbox.dims, coords = ALbox.coords)
    return da_masked

def compute_streamfunction_cm2mc(o: xr.Dataset, 
                                 mask: xr.DataArray|None = None, 
                                 xname: str ='xt_ocean', 
                                 zname: str ='st_ocean') -> xr.DataArray:
    masstr = (o["ty_trans"].cumsum(dim = zname)          
              - o["ty_trans"].sum(dim = zname)         
              + o["ty_trans_gm"]
              + o["ty_trans_submeso"])
    if mask is not None:
        masstr = masstr.where(mask>0)
    sf = masstr.sum(xname)
    return sf

def get_timeseries(
    da: xr.DataArray,
    dz: xr.DataArray,
    zrange: tuple,
    mask: xr.DataArray | None = None,
    zname: str = "st_ocean",
    meandim: str = "xt_ocean",
) -> xr.DataArray:
    
    if mask is not None:
        da = da.where(mask > 0)
    
    da = da.sel({zname: slice(*zrange)})
    dz = dz.sel({zname: slice(*zrange)})
    
    daH = (da * dz).sum(zname) / dz.sum(zname)

    return daH.mean(meandim)

def boxcar_smooth(da: xr.DataArray, width: int, dim: str = "time") -> xr.DataArray:
    window = 2 * width + 1

    padded = da.pad({dim: width}, mode="edge")

    smoothed = (
        padded
        .rolling({dim: window}, center=True)
        .mean()
    )

    return smoothed.isel({dim: slice(width, -width)})

def normalize_data(data, t='time'):
    data_mean = data.mean(dim = t)
    data_std = data.std(dim=t)
    normalized_data = (data - data_mean) / data_std
    return normalized_data

def calculate_anomalies(da, t='time', timecut=True, norm = False, smooth=True):
    if timecut:
        da = da.isel({t: slice(-500, None)})
    if smooth:
        da = boxcar_smooth(da, 10, t)
    if norm:
        anom = normalize_data(da, t)
    else:
        da_dimmean = da.mean(t)
        anom = da - da_dimmean
    return anom

def create_ts_dict(ds: xr.Dataset, HC_conv, mask: bool = False):
    if mask:
        AL_mask_t = get_AL_mask(ds, 'salt')
        AL_mask_ytrans = get_AL_mask(ds, 'ty_trans')
    else:
        AL_mask_t = None
        AL_mask_ytrans = None

    salt_subsurface = get_timeseries(ds['salt'], ds['dht'], (150, 600), AL_mask_t)
    HC_deep = get_timeseries(ds['temp']*ds['rho']*3985.0*1.0e-6, ds['dht'], (1500, 6000), AL_mask_t)
    sf = compute_streamfunction_cm2mc(ds, AL_mask_ytrans)

    try:
        client, cluster = connect_dask_cluster()
        sf = sf.compute()
        salt_subsurface = salt_subsurface.compute()
        HC_deep = HC_deep.compute()
    finally:
        client.close()
        cluster.close()
    
    if mask is not None:
        if not ispickleexists("sf_AL_CM2Mc_ann", 'data/'):
            savepickle("sf_AL_CM2Mc_ann", 'data/', sf)

    AABW = -sf.sel({'st_ocean': slice(1000, 6000)}).min('st_ocean')
    HC_plot = calculate_anomalies(HC_deep, norm=True)
    SO_plot = calculate_anomalies(salt_subsurface, norm=True)
    AABW_plot = calculate_anomalies(AABW)
    CONV_plot = -calculate_anomalies(HC_conv, norm=True, smooth=False)

    plot_dict = {
        "Subsurface Salinity Anomaly (normalised)": SO_plot,
        "Deep Ocean Heat Content Anomaly (normalised)": HC_plot,
        "AABW Strength Anomaly (Sv)": AABW_plot,
        "convection index": CONV_plot
    }
    return plot_dict

def plot_hovmoller(plot_dict: dict, savefig: str | None = None, figsize: tuple = (6.5,6.5)):
    plot_list = list(plot_dict.keys())
    time_range = np.arange(len(plot_dict[plot_list[0]]['time']))

    fig = plt.figure(figsize=figsize)
    fig.patch.set_visible(False)
    gs = gridspec.GridSpec(4, 2, width_ratios=[50, 1], hspace=0.1, wspace=0.05)

    v_list = [2.25, 2.25, 8]
    all_ticks = [-80, -60, -40, -20, 0, 20, 40, 60, 80]

    sub_text = ['a.', 'b.', 'c.', 'd.']
    
    labels = [
        "80°S" if tick == -80 else
        "40°S" if tick == -40 else
        "0°"    if tick == 0 else
        "40°N" if tick == 40 else
        "80°N" if tick == 80 else "" 
        for tick in all_ticks
    ]

    newcmap = cmocean.tools.crop_by_percent(plt.cm.bwr, 20, which='both', N=None)

    for i in range(4):
        ax = fig.add_subplot(gs[i, 0])
        plt_data = plot_dict[plot_list[i]]
        
        if i < 3:
            spatial_dim = plt_data.dims[1]
            plt_data = plt_data.dropna(dim=spatial_dim)
            if i == 2:
                plt_data = plt_data.sel({spatial_dim: slice(None, 45)})
            im = ax.contourf(
                time_range,
                plt_data[spatial_dim].values,
                plt_data.values.T,
                vmin=-v_list[i],
                vmax=v_list[i],
                levels=30,
                cmap=newcmap,
                extend='both'
            )
            ax.set_yticks(all_ticks)
            ax.set_yticklabels(labels)
            ax.set_ylim(plt_data[spatial_dim].values[0], plt_data[spatial_dim].values[-1])
            if i == 1:
                ax.set_ylabel('Latitude')

            cax = fig.add_subplot(gs[i, 1])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(
                axis='y',          # Apply to the vertical axis of the colorbar
                direction='in',    # Ticks point inward
                # length=5,          # Length of the tick lines
                # width=1,           # Thickness of the tick lines
                # color='black',     # Ensure they are visible against the colors
            )
            if i < 2:
                cb.set_ticks([-2, -1, 0, 1, 2])
            cax.set_ylim(-v_list[i], v_list[i])

            ax.tick_params(labelbottom=False)

            ax.text(
                0.99, 0.92,                # X and Y in axis coordinates (0 to 1)
                plot_list[i],           # The text string
                transform=ax.transAxes,    # Essential for consistent placement
                # fontsize=12,
                # fontweight='bold',
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2) # Optional background box
            )
            
        else:
            ax.plot(time_range, plt_data.values, color='grey')
            ax.set_ylabel(plot_list[i])
            ax.set_xlabel('Time (year)')
        ax.set_xlim(0, time_range[-1]+1)
        ax.text(
            0.02, 0.92,        
            sub_text[i],        
            transform=ax.transAxes,    
            fontweight='bold',
            verticalalignment='top',
            # bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2)
        )
    plt.subplots_adjust(left=0.1, bottom=0.065, right=0.95, top=0.99)
    
    if savefig:
        fig.savefig(savefig, format='pdf')
        print(f"Figure saved to {savefig}")


def main():
    # filter some warning messages
    import warnings
    warnings.filterwarnings("ignore")

    ds = xr.open_mfdataset('../../data/CM2Mc/spinup/ocean_month.nc*')
    HC_conv = openpickle('HC_ann_cm2mc','data/')

    plot_nomask = create_ts_dict(ds, HC_conv, mask= False)
    # plot_masked = create_ts_dict(ds, HC_conv, mask= True)

    plot_hovmoller(plot_nomask, "f02.PropogationCM2Mc_nomask.pdf")
    # plot_hovmoller(plot_masked, "f02.PropogationCM2Mc_AL.pdf")


if __name__ == "__main__":
    main()



