import xarray as xr
import numpy as np
from myfunctions import openpickle, select_month, ispickleexists, savepickle, connect_dask_cluster, cal_mld, ReadDataFromNCAR
import gsw

def convarea_depth(mld, convdepth):
    conv = xr.where(mld >= convdepth, 1, 0)
    conv_area = conv.sum(dim = 'time')
    conv_out = xr.where(conv_area > 0, 1, 0)
    if "lev" in conv_out.coords:
        conv_out = conv_out.drop_vars('lev')
    return conv_out

def convarea_std(mld, stdvalue):
    conv_area = xr.where(mld.std(dim = 'time', skipna = True) > stdvalue, 1, 0)
    return conv_area

def cal_sigma_from_ts(so, thetao):
    thetao = thetao.where(thetao > -10)
    so = so.where(so > 0)
    sigma0 = gsw.sigma0(so, thetao)
    return sigma0

def convection_in_models():
    
    # CM2Mc (annual)
    ds_cm2mc = xr.open_mfdataset('../../data/CM2Mc/*')
    ds_cm2mc = ds_cm2mc.rename({"st_ocean": "lev", 'xt_ocean': 'x', 'yt_ocean': 'y', 'geolat_t': 'lat', 'geolon_t': 'lon'})
    sigma0_cm2mc = cal_sigma_from_ts(ds_cm2mc.salt, ds_cm2mc.temp)
    sigma0_cm2mc_sliced = sigma0_cm2mc.isel(time = slice(-500, None)).sel(y = slice(-90, -40))
    sigma0_diff500_cm2mc = sigma0_cm2mc_sliced.sel(lev = 500, method='nearest', drop=True) - sigma0_cm2mc_sliced.isel(lev = 0, drop=True)
    sigma0_diff500_cm2mc_ann = sigma0_diff500_cm2mc.mean('time')
    mld_cm2mc = ds_cm2mc.mld
    mld_cm2mc_sliced = mld_cm2mc.isel(time = slice(-500, None)).sel(y = slice(-90, -40))
    convection_cm2mc = convarea_std(mld_cm2mc_sliced, 200)

    # esm2g (monthly, using september data for calculation)
    ds_esm2g_thetao = xr.open_mfdataset('../../data/CMIP5/thetao_Omon_GFDL-ESM2G_*')
    ds_esm2g_so = xr.open_mfdataset('../../data/CMIP5/so_Omon_GFDL-ESM2G_*')
    sigma0_esm2g = cal_sigma_from_ts(ds_esm2g_so.so, ds_esm2g_thetao.thetao-273.15)
    sigma0_esm2g = sigma0_esm2g.rename({'rlat': 'y', 'rlon': 'x'})
    sigma0_esm2g_sliced = sigma0_esm2g.sel(y=slice(-90, -40))
    mld_esm2g_calculated = cal_mld(select_month(sigma0_esm2g_sliced, 9))

    sigma0_diff500_esm2g = sigma0_esm2g_sliced.sel(lev = 500, method='nearest', drop=True) - sigma0_esm2g_sliced.isel(lev = 0, drop=True)
    sigma0_diff500_esm2g_sep = select_month(sigma0_diff500_esm2g, 9).mean('time')
    sigma0_diff500_esm2g_ann = sigma0_diff500_esm2g.mean('time')

    convection_esm2g_calculated = convarea_depth(mld_esm2g_calculated, 2000)

    # cm3
    ds_CM3_mlotst = xr.open_mfdataset('../../data/CMIP5/mlotst_Omon_GFDL-CM3_*')
    ds_CM3_thetao = xr.open_mfdataset('../../data/CMIP5/thetao_Omon_GFDL-CM3_*')
    ds_CM3_so = xr.open_mfdataset('../../data/CMIP5/so_Omon_GFDL-CM3_*')
    sigma0_CM3 = cal_sigma_from_ts(ds_CM3_so.so, ds_CM3_thetao.thetao-273.15)
    sigma0_CM3 = sigma0_CM3.rename({'rlat': 'y', 'rlon': 'x'})
    sigma0_CM3_sliced = sigma0_CM3.sel(y=slice(-90, -40))
    mld_cm3_calculated = cal_mld(select_month(sigma0_CM3_sliced, 9))    
    mld_cm3_sliced = select_month(ds_CM3_mlotst.mlotst, 9).sel(rlat=slice(-90, -40))

    convection_cm3 = convarea_depth(mld_cm3_sliced, 2000)
    convection_cm3 = convection_cm3.rename({'rlon':'x', 'rlat': 'y'})
    convection_cm3_calculated = convarea_depth(mld_cm3_calculated, 2000)

    # CM4
    ds_CM4_mld = openpickle('GFDL-CM4','../../SO_data/data_mld/')
    mld_cm4 = ds_CM4_mld.mld
    ds_CM4_thetao = ReadDataFromNCAR(variable_id = 'thetao', table_id = 'Omon', grid_label = 'gn')
    ds_CM4_so = ReadDataFromNCAR(variable_id = 'so', table_id = 'Omon', grid_label = 'gn')
    sigma0_cm4 = cal_sigma_from_ts(ds_CM4_so.so, ds_CM4_thetao.thetao)
    sigma0_cm4_sliced = sigma0_cm4.sel(y=slice(-90, -40))
    sigma0_diff500_cm4 = sigma0_cm4_sliced.sel(lev = 500, method='nearest', drop=True) - sigma0_cm4_sliced.isel(lev = 0, drop=True)
    sigma0_diff500_cm4_sep = select_month(sigma0_diff500_cm4, 9).mean('time')
    sigma0_diff500_cm4_ann = sigma0_diff500_cm4.mean('time')
    
    convection_cm4 = convarea_depth(mld_cm4, 2000)

    convection_dict = {
        'convection_cm2mc': convection_cm2mc,
        'convection_cm3': convection_cm3,
        'convection_cm3_calculated': convection_cm3_calculated,
        'convection_esm2g_calculated': convection_esm2g_calculated,
        'convection_cm4': convection_cm4,
        'sigma0_diff500_cm2mc_ann': sigma0_diff500_cm2mc_ann,
        'sigma0_diff500_esm2g_sep': sigma0_diff500_esm2g_sep,
        'sigma0_diff500_esm2g_ann': sigma0_diff500_esm2g_ann,
        'sigma0_diff500_cm4_sep': sigma0_diff500_cm4_sep,
        'sigma0_diff500_cm4_ann': sigma0_diff500_cm4_ann
    }
    
    for key in convection_dict.keys():
        if ispickleexists(key, 'data/'):
            print(f'{key} already exists, skipping...')
        else:
            try:
                client, cluster = connect_dask_cluster()
                convection_file = convection_dict[key].compute()
                savepickle(key, 'data/', convection_file)
            finally:
                client.close()
                cluster.close()


def cal_dz_from_lev_bnds(lev_bnds):
    dz = lev_bnds.isel(bnds=1) - lev_bnds.isel(bnds=0)
    return dz

def model_convection_index(dens=1026.0, cp=3991.86795711963):
    convection_list = ['convection_cm2mc', 'convection_cm3', 'convection_esm2g_calculated']
    ds_cm2mc = xr.open_mfdataset('../../data/CM2Mc/*')
    ds_cm2mc = ds_cm2mc.rename({"st_ocean": "lev", 'xt_ocean': 'x', 'yt_ocean': 'y'})
    ds_CM3_thetao = xr.open_mfdataset('../../data/CMIP5/thetao_Omon_GFDL-CM3_*')
    ds_ESM2G_thetao = xr.open_mfdataset('../../data/CMIP5/thetao_Omon_GFDL-ESM2G_*')
    temp_list = [ds_cm2mc.temp+273.15, ds_CM3_thetao.thetao, ds_ESM2G_thetao.thetao]
    dz_list = [ds_cm2mc.dht, cal_dz_from_lev_bnds(ds_CM3_thetao.lev_bnds), cal_dz_from_lev_bnds(ds_ESM2G_thetao.lev_bnds)]
    for key in convection_list:
        if ispickleexists(key, 'data/'):
            convection = openpickle(key, 'data/')
            temperature = temp_list[convection_list.index(key)]
            dz = dz_list[convection_list.index(key)]
            zname = 'lev'
            if "cm2mc" in key:
                savename = 'HC_ann_cm2mc'
                savetempname = 'temp_cm2mc'
            elif "cm3" in key:
                temperature = temperature.rename({'rlon':'x', 'rlat': 'y'})
                savename = 'HC_ann_cm3'
            elif "esm2g" in key:
                temperature = temperature.rename({'rlon':'x', 'rlat': 'y'})
                convection = convection.sel({'x': slice(-60, 50)})
                savename = 'HC_ann_esm2g'
                savetempname = 'temp_esm2g'
            if not ispickleexists(savename, 'data/'):
                heat_content = cp * dens * temperature * dz
                heat_content_conv = heat_content.where(convection>0, drop=True)
                heat_content2000 = heat_content_conv.sel({zname: slice(0, 2001)}).sum(zname)
                heat_content2000_mean = heat_content2000.mean(('x', 'y'))
                if "cm2mc" not in key:
                    hc_ann = heat_content2000_mean.groupby('time.year').mean('time')
                else:
                    hc_ann = heat_content2000_mean
                try:
                    client, cluster = connect_dask_cluster()
                    hc_ann_file = hc_ann.compute()
                    savepickle(savename, 'data/', hc_ann_file)
                finally:
                    client.close()
                    cluster.close()
            if not ispickleexists(savetempname, 'data/'):
                temp = temperature - 273.15
                temp_conv = temp.where(convection>0, drop=True).mean(('x', 'y'))
                try:
                    client, cluster = connect_dask_cluster()
                    temp_conv_file = temp_conv.compute()
                    savepickle(savetempname, 'data/', temp_conv_file)
                finally:
                    client.close()
                    cluster.close()
    ds_CM4_thetao = ReadDataFromNCAR(variable_id = 'thetao', table_id = 'Omon', grid_label = 'gn')
    conv_ws_cm4 = openpickle('conv_ws', 'data/')
    conv_rs_cm4 = openpickle('conv_rs', 'data/')
    temp_ws_cm4 = ds_CM4_thetao.thetao.where(conv_ws_cm4 > 0, drop=True).mean(('x', 'y'))
    temp_rs_cm4 = ds_CM4_thetao.thetao.where(conv_rs_cm4 > 0, drop=True).mean(('x', 'y'))
    try:
        client, cluster = connect_dask_cluster()
        if not ispickleexists('temp_ws_cm4', 'data/'):
            temp_ws_cm4 = temp_ws_cm4.compute()
            savepickle('temp_ws_cm4', 'data/', temp_ws_cm4)
        if not ispickleexists('temp_rs_cm4', 'data/'):
            temp_rs_cm4 = temp_rs_cm4.compute()
            savepickle('temp_rs_cm4', 'data/', temp_rs_cm4)
    finally:
        client.close()
        cluster.close()


def main():
    # filter some warning messages
    import warnings
    warnings.filterwarnings("ignore")
    convection_in_models()
    model_convection_index()

if __name__ == "__main__":
    main()