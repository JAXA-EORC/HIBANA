import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import glob
import h5py
import cartopy.crs as ccrs
import netCDF4
import calendar
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.layers import LSTM, Dense
from keras.wrappers.scikit_learn import KerasRegressor
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import time
import subprocess
import datetime as dt
from mymod import stat_calc as sc
from mymod import data_loader as dl
from mymod import general as ge
train_YYYY_list = ('2001', '2002', '2003', '2004', '2005', '2006', '2007', '2008', '2009', '2010')
test_YYYY_list = np.arange(2009, 2023, 1)
test_YYYY_list = np.arange(2002, 2004, 1)
start_YYYYMM = 200102
end_YYYYMM = 202503
image_switch = 1
future_switch = 0
anomaly_show_switch = 0
calc_norm_param_switch = 0
kona_switch = 1
MIROC6_switch = 0
MIROC6_train_switch = 0
FWI_powerlaw_correction_switch = 0
sensitivity_switch = 0
tgt_bias = 'tmean-10'
tgt_bias = 'tmean-5'
tgt_bias = 'wind10'
limited_FWIs_switch = 1
balance_sampling_switch = 0
sample_times = 2
log_switch = 0
PINNs_switch = 0
tgt_xlen, tgt_ylen = (720, 360)
tgt_xlen_test, tgt_ylen_test = (720, 360)
train_mode = 0
test_mode = 1
hist_switch = 0
gradcam_switch = 0
shap_switch = 0
if kona_switch == 0:
    import shap
datalimit = 150000
spectra_switch = 1
minimize_rate = 1
normalize_switch = 1
region_cut_switch = 1
channels_label = ('KBDI', 'FDI_VPD', 'FWI')
unit_list = ('[dimensionless]', '[dimensionless]', '[dimensionless]')
dim = len(channels_label)
past_month_num = 9
channels = np.arange(1, dim + 1)
print(channels)
limited_FWIs_switch_str = '_limFWIs'
region_cut_switch_str = ''
balance_sampling_switch_str = ''
log_switch_str = ''
PINNs_switch_str = ''
epochs = 30
batch_size = 50
validation_split = 0.1
mizumashi_rate = 1
fraction_th = 0.8
label_name = str(channels_label)[1:-1].replace("', '", '_').replace("'", '').replace(',', '') + '_notBIN_LSTM{0}_GFED5_LAI_LCfrac{1}_size{2}-{3}_batch{4}_mizumashi{5}_NoAnomaly{6}{7}{8}{9}{10}_{11}-{12}_{13}'.format(past_month_num, fraction_th, tgt_ylen, tgt_xlen, batch_size, mizumashi_rate, limited_FWIs_switch_str, region_cut_switch_str, balance_sampling_switch_str, log_switch_str, PINNs_switch_str, train_YYYY_list[0], train_YYYY_list[-1], datalimit)
modelname = 'regres_weights_' + label_name
output_path = 'images/' + label_name + '/'
model_path = 'models/'
LC_path = 'anc/LC_GLC2000/LC_720_320.npy'
GFED_regions_path = 'anc/GFED/GFED_regions_720_360.npy'
t_start = time.time()

def save_tmp_image(name, data, date, unit):
    if image_switch == 1:
        if not os.path.exists('./tmp_data/'):
            os.mkdir('./tmp_data/')
        if not os.path.exists('./tmp_data/' + name):
            os.mkdir('./tmp_data/' + name)
        plt.imshow(data)
        plt.xlabel('X [pixel]')
        plt.ylabel('Y [pixel]')
        plt.colorbar(label=name + '\n' + unit)
        if name == 'GFED':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'GFED_bin':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_SSRD':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_PRCT':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_PRCT_3M':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_GDT':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_GDU':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_GDV':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_ws':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_GDQ':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'TE_ET':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_AGB':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_LST':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_NDVI':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_SICE':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_SWR':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SGLI_ET':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'FAO_GSOC':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'DEM':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'GS_SPI':
            plt.clim(-2, 2)
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'GDP':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'Rh':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'POP':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'SLOPE':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'GDP':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'DIST_URBAN':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'FAO_GSOC':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'KBDI':
            plt.clim(0, 800)
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'LULC':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'PRCT':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'FDI_VPD':
            plt.clim(0, 70)
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'FDI_VPD_norm':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'NDVI':
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        if name == 'FWI':
            plt.clim(0, 70)
            plt.savefig('./tmp_data/' + name + '/' + name + '_' + date + '.png')
        plt.close()

def GFED_loader(YYYY, MM):
    GFED_h5_path_list = glob.glob('anc/GFED/GFED5_Beta_monthly_' + YYYY + '.nc')
    if len(GFED_h5_path_list) > 0:
        GFED_h5_path = GFED_h5_path_list[0]
        with h5py.File(GFED_h5_path, 'r') as f:
            try:
                if 'GFED5' in GFED_h5_path:
                    basis_regions = np.array(f['basisregions'])
                    GFED = np.array(f['burned_area'][int(MM) - 1])
                elif 'GFED4' in GFED_h5_path:
                    basis_regions = np.array(f['ancill']['basis_regions'])
                    GFED = np.array(f['burned_area'][MM]['burned_fraction'])
            except:
                print('No target dataset in GFED')
                quit()
        ylen, xlen = GFED.shape
        print(GFED_h5_path_list)
        print('x{0} y{1}'.format(xlen, ylen))
        unit = '[Fraction of grid cell]'
        save_tmp_image('GFED', GFED, YYYY + MM, unit)
        return (GFED, basis_regions)
    else:
        print('No GFED data... {0}'.format('anc/GFED/*' + YYYY + '*hdf5'))
        return None

def TE_netCDF_loader(path, YYYY, MM, tgt_dataset_name):
    monthly_day_counts = calendar.monthrange(int(YYYY), int(MM))[1]
    MM = int(MM) - 1
    nc_file = netCDF4.Dataset(path, 'r')
    data = np.array(nc_file[tgt_dataset_name][MM])
    x_len = data.shape[1]
    y_len = data.shape[2]
    data = data.reshape(x_len, y_len)
    data = np.flipud(data)
    data = np.where(data > 10000000000.0, np.nan, data)
    if 'SSRD' in tgt_dataset_name:
        data = data * 24 * 3600 / 1000000.0
    if 'PRCT' in tgt_dataset_name:
        data = data * 24 * 3600 * monthly_day_counts
    if 'GDT' in tgt_dataset_name:
        data = data - 273.15
    if 'GDQ' in tgt_dataset_name:
        data = data
    if 'ET' in tgt_dataset_name:
        data = data * 24 * 3600 * monthly_day_counts
    if 'EB' in tgt_dataset_name:
        data = data * 24 * 3600 * monthly_day_counts
    if 'EI' in tgt_dataset_name:
        data = data * 24 * 3600 * monthly_day_counts
    if 'GLW' in tgt_dataset_name:
        data = data
    return data

def GDP_netCDF_loader(path, YYYY, MM, tgt_dataset_name):
    nc_file = netCDF4.Dataset(path, 'r')
    print('*')
    print(nc_file)
    print('*')
    YYYY = int(YYYY)
    if YYYY < 1995:
        YYYY_idx = 0
    if YYYY >= 1995:
        YYYY_idx = 1
    if YYYY >= 2010:
        YYYY_idx = 2
    data = np.array(nc_file[tgt_dataset_name][YYYY_idx])
    y_len, x_len = data.shape
    data = data.reshape(y_len, x_len)
    data = np.where(data == -9, np.nan, data)
    return data

def GS_dat_loader(path):
    size = (2880, 480)
    hsize = 105

    def loading_binary(path):
        with open(path, 'rb') as fp:
            head = fp.read(hsize)

    def bin2array(path, datatype):
        bin = np.fromfile(path, dtype=datatype)
        print('**')
        org_pixel_num = len(bin)
        new_pixel_num = size[0] * size[1]
        diff = org_pixel_num - new_pixel_num
        print('org', org_pixel_num)
        print('new', new_pixel_num)
        print('diff', diff)
        bin = bin[diff:]
        data = np.reshape(bin, [size[1], size[0]])
        data = data.astype('float')
        data = cv2.resize(data, (size[0], size[1] * 2))
        dummy = np.full([240, 2880], np.nan)
        data = np.vstack([dummy, data])
        data = np.vstack([data, dummy])
        data = np.where((data > 10) | (data < -10), np.nan, data)
        return data
    loading_binary(path)
    data = bin2array(path, datatype=np.float16)
    return data

def SGLI_TILE_loader(path, tgt_name):
    with h5py.File(path, 'r') as f:
        value = f['Image_data'][tgt_name][()]
        invalid_DN = f['Image_data'][tgt_name].attrs['Error_DN'][0]
        min_DN = f['Image_data'][tgt_name].attrs['Minimum_valid_DN'][0]
        max_DN = f['Image_data'][tgt_name].attrs['Maximum_valid_DN'][0]
        slope = f['Image_data'][tgt_name].attrs['Slope'][0]
        offset = f['Image_data'][tgt_name].attrs['Offset'][0]
        with np.errstate(invalid='ignore'):
            value = np.where(value == invalid_DN, np.nan, value)
            value = np.where(value < min_DN, np.nan, value)
            value = np.where(value > max_DN, np.nan, value)
        value = value * slope + offset
    return value

def JASMES_L3_loader(path, tgt_name):
    with h5py.File(path, 'r') as f:
        value = f[tgt_name][()]
        invalid_DN = f[tgt_name].attrs['missing_value'][0]
        min_DN = f[tgt_name].attrs['valid_min'][0]
        max_DN = f[tgt_name].attrs['valid_max'][0]
        slope = f[tgt_name].attrs['scale_factor'][0]
        offset = f[tgt_name].attrs['add_offset'][0]
        with np.errstate(invalid='ignore'):
            value = np.where(value == invalid_DN, np.nan, value)
            value = np.where(value < min_DN, np.nan, value)
            value = np.where(value > max_DN, np.nan, value)
        value = value * slope + offset
    tgt_ylen, tgt_xlen = value.shape
    lat_list = np.linspace(90, -90, tgt_ylen)
    lon_list = np.linspace(-180, 180, tgt_xlen)
    LON, LAT = np.meshgrid(lon_list, lat_list)
    return (value, LAT)

def left_right_switch(data):
    size = data.shape
    data_right = data[:, 0:int(size[1] / 2 + 0.5)]
    data_left = data[:, int(size[1] / 2 + 0.5):]
    data = np.hstack((data_left, data_right))
    return data

def DEM_loader(path):
    size = (7200, 3601)
    hsize = 105

    def loading_binary(path):
        with open(path, 'rb') as fp:
            head = fp.read(hsize)

    def bin2array(path, datatype):
        bin = np.fromfile(path, dtype=datatype)
        org_pixel_num = len(bin)
        new_pixel_num = size[0] * size[1]
        diff = org_pixel_num - new_pixel_num
        bin = bin[diff:]
        data = np.reshape(bin, [size[1], size[0]])
        data = cv2.resize(data, size)
        return data
    loading_binary(path)
    data = bin2array(path, datatype=np.int16)
    return data

def tiff_loader(path, info):
    src = gdal.Open(path)
    value = src.GetRasterBand(1).ReadAsArray()
    meta = src.GetMetadata()
    for l in info:
        if 'Minimum=' in l:
            min_DN = float(l.split('Minimum=')[1].split(',')[0])
        if 'Maximum=' in l:
            max_DN = float(l.split('Maximum=')[1].split(',')[0])
        if 'Upper Left' in l:
            ul_lon, ul_lat = (float(l.split('(')[1].split(',')[0]), float(l.split('(')[1].split(',')[1].split(')')[0]))
        if 'Lower Right' in l:
            lr_lon, lr_lat = (float(l.split('(')[1].split(',')[0]), float(l.split('(')[1].split(',')[1].split(')')[0]))
        if 'Pixel Size' in l:
            pix_size = float(l.split('(')[1].split(',')[0])
    with np.errstate(invalid='ignore'):
        value = np.where(value < min_DN, np.nan, value)
        value = np.where(value > max_DN, np.nan, value)
    ylen, xlen = value.shape
    upper_nan_ylen = int((90.0 - ul_lat) / pix_size + 0.5)
    lower_nan_ylen = int((90.0 + lr_lat) / pix_size + 0.5)
    upper_nan_array = np.full((upper_nan_ylen, xlen), np.nan)
    lower_nan_array = np.full((lower_nan_ylen, xlen), np.nan)
    value = np.vstack([upper_nan_array, value])
    value = np.vstack([value, lower_nan_array])
    return value

def dataset_creator(YYYY_list, tgt_xlen, tgt_ylen):
    X_list = []
    Y_list = []
    dataset_YYYYMM_list = []
    num = 0
    for YYYY in YYYY_list:
        YYYY = str(YYYY).zfill(4)
        for MM in range(1, 13):
            MM = str(MM).zfill(2)
            print('\n****{0} {1}****'.format(YYYY, MM))
            monthly_day_counts = calendar.monthrange(int(YYYY), int(MM))[1]
            if int(YYYY + MM) < start_YYYYMM:
                continue
            if int(YYYY + MM) > end_YYYYMM:
                continue
            print('### Loading GFED ###')
            if int(YYYY) < 2002 or int(YYYY) > 2020:
                GFED, basis_regions = GFED_loader('2010', MM)
                GFED = np.load('anc/GFED_climate/climate_GFED5_{0}.npy'.format(MM))
                GFED = cv2.resize(GFED, (tgt_xlen, tgt_ylen))
            else:
                GFED, basis_regions = GFED_loader(YYYY, MM)
                GFED = cv2.resize(GFED, (tgt_xlen, tgt_ylen))
                GFED = left_right_switch(GFED)
            basis_regions, basis_regions_fraction = dl.resize_with_one_hot(basis_regions, (tgt_ylen, tgt_xlen))
            basis_regions = left_right_switch(basis_regions)
            GFED_bin = np.where(GFED == 0, 0, 1)
            unit = '[Fraction of grid cell]'
            save_tmp_image('GFED', GFED, YYYY + MM, unit)
            valid_area = np.where(basis_regions > 0, 1, np.nan)
            print('GFED min, max', np.nanmin(GFED), np.nanmax(GFED))
            print('GFED ave, std', np.nanmean(GFED), np.nanstd(GFED))
            print('### Loading input ###')
            if 'SGLI_AGB' in channels_label:
                SGLI_AGB = np.load('anc/AGB_SGLI/images/output/averaged_AGB.npy')
                unit = '[ton/ha]'
                SGLI_AGB = cv2.resize(SGLI_AGB, (tgt_xlen, tgt_ylen))
                SGLI_AGB = left_right_switch(SGLI_AGB)
                print('averaged AGB = {0:.2f} {1}'.format(np.nanmean(SGLI_AGB), unit))
                save_tmp_image('SGLI_AGB', SGLI_AGB, YYYY + MM, unit)
                nan_area = np.where(SGLI_AGB > -999, False, True)
            if 'SGLI_LST' in channels_label:
                SGLI_LST_path_list = sorted(glob.glob('input/LST__1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                if not len(SGLI_LST_path_list) > 0:
                    print('Not found :{0}'.format('input/LST__1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                    quit()
                SGLI_LST_path = SGLI_LST_path_list[0]
                SGLI_LST = SGLI_TILE_loader(SGLI_LST_path, 'LST_AVE')
                unit = '[K]'
                SGLI_LST = cv2.resize(SGLI_LST, (tgt_xlen, tgt_ylen))
                SGLI_LST = left_right_switch(SGLI_LST)
                print('averaged LST = {0:.2f} {1}'.format(np.nanmean(SGLI_LST), unit))
                save_tmp_image('SGLI_LST', SGLI_LST, YYYY + MM, unit)
                nan_area = np.where(SGLI_LST > -999, False, True)
            if 'SGLI_NDVI' in channels_label:
                SGLI_NDVI_path_list = sorted(glob.glob('input/NDVI_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                if not len(SGLI_NDVI_path_list) > 0:
                    print('Not found :{0}'.format('input/NDVI_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                    quit()
                SGLI_NDVI_path = SGLI_NDVI_path_list[0]
                SGLI_NDVI = SGLI_TILE_loader(SGLI_NDVI_path, 'NDVI_AVE')
                unit = '[dimensionless]'
                SGLI_NDVI = cv2.resize(SGLI_NDVI, (tgt_xlen, tgt_ylen))
                SGLI_NDVI = left_right_switch(SGLI_NDVI)
                print('averaged NDVI = {0:.2f} {1}'.format(np.nanmean(SGLI_NDVI), unit))
                save_tmp_image('SGLI_NDVI', SGLI_NDVI, YYYY + MM, unit)
                nan_area = np.where(SGLI_NDVI > -999, False, True)
            if 'SGLI_SICE' in channels_label:
                SGLI_SICE_path_list = sorted(glob.glob('input/SICE_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                if not len(SGLI_SICE_path_list) > 0:
                    print('Not found :{0}'.format('input/SICE_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                    quit()
                SGLI_SICE_path = SGLI_SICE_path_list[0]
                SGLI_SICE = SGLI_TILE_loader(SGLI_SICE_path, 'SICE_Stat')
                unit = '[dimensionless]'
                SGLI_SICE = cv2.resize(SGLI_SICE, (tgt_xlen, tgt_ylen))
                SGLI_SICE = left_right_switch(SGLI_SICE)
                print('averaged SICE = {0:.2f} {1}'.format(np.nanmean(SGLI_SICE), unit))
                save_tmp_image('SGLI_SICE', SGLI_SICE, YYYY + MM, unit)
                nan_area = np.where(SGLI_SICE > -999, False, True)
            if 'SGLI_SWR' in channels_label:
                SGLI_SWR_path_list = sorted(glob.glob('input/SWR_/{0}/GC1SG1_*D01D_D0000*nc'.format(YYYY + MM)))
                if not len(SGLI_SWR_path_list) > 0:
                    print('Not found :{0}'.format('input/SWR_/{0}/GC1SG1_*D01D_D0000*nc'.format(YYYY + MM)))
                    quit()
                SGLI_SWR_list = []
                for SGLI_SWR_path in SGLI_SWR_path_list:
                    SGLI_SWR, lat = JASMES_L3_loader(SGLI_SWR_path, 'SWR')
                    unit = '[W/m^2]'
                    SGLI_SWR = cv2.resize(SGLI_SWR, (tgt_xlen, tgt_ylen))
                    nan_area = np.where(SGLI_SWR > -999, False, True)
                    SGLI_SWR_list.append(SGLI_SWR)
                SGLI_SWR = np.nanmean(SGLI_SWR_list, axis=0)
                print('averaged SWR = {0:.2f} {1}'.format(np.nanmean(SGLI_SWR), unit))
                save_tmp_image('SGLI_SWR', SGLI_SWR, YYYY + MM, unit)
            if 'SGLI_ET' in channels_label:
                SGLI_ET_path_list = sorted(glob.glob('input/ETID_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                if not len(SGLI_ET_path_list) > 0:
                    print('Not found :{0}'.format('input/ETID_1M/{0}/GC1SG1_*D01M_D0000*h5'.format(YYYY + MM)))
                    quit()
                SGLI_ET_path = SGLI_ET_path_list[0]
                SGLI_ET = SGLI_TILE_loader(SGLI_ET_path, 'ET_1M')
                unit = '[mm/month]'
                SGLI_ET = cv2.resize(SGLI_ET, (tgt_xlen, tgt_ylen))
                SGLI_ET = left_right_switch(SGLI_ET)
                print('averaged ET = {0:.2f} {1}'.format(np.nanmean(SGLI_ET), unit))
                save_tmp_image('SGLI_ET', SGLI_ET, YYYY + MM, unit)
                nan_area = np.where(SGLI_ET > -999, False, True)
            print(channels_label)
            if 'TE_SSRD' in channels_label:
                TE_SSRD_path_list = sorted(glob.glob('./anc/TE/monthly/*/*SSRD*' + YYYY + '*.nc'))
                if not len(TE_SSRD_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*SSRD*' + YYYY + '*.nc'))
                    quit()
                TE_SSRD_path = TE_SSRD_path_list[0]
                TE_SSRD = TE_netCDF_loader(TE_SSRD_path, YYYY, MM, 'SSRD')
                unit = '[MJ/m^2/day]'
                ylen, xlen = TE_SSRD.shape
                print(TE_SSRD_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_SSRD = {0:.2f} {1}'.format(np.nanmean(TE_SSRD), unit))
                save_tmp_image('TE_SSRD', TE_SSRD, YYYY + MM, unit)
            if 'TE_PRCT' in channels_label:
                TE_PRCT_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GPRCT*' + YYYY + '*.nc'))
                if not len(TE_PRCT_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GPRCT*' + YYYY + '*.nc'))
                    quit()
                TE_PRCT_path = TE_PRCT_path_list[0]
                TE_PRCT = TE_netCDF_loader(TE_PRCT_path, YYYY, MM, 'GPRCT')
                unit = '[mm/month]'
                ylen, xlen = TE_PRCT.shape
                print(TE_PRCT_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('TE_PRCT = {0:.5f} {1}'.format(np.nanmean(TE_PRCT), unit))
                save_tmp_image('TE_PRCT', TE_PRCT, YYYY + MM, unit)
                PRCT_climate = np.load('anc/TE_climate/PRCT_climate_{0}.npy'.format(MM))
                PRCT_climate = cv2.resize(PRCT_climate, (tgt_xlen, tgt_ylen))
                TE_PRCT_anom = TE_PRCT - PRCT_climate
            if 'TE_PRCT_3M' in channels_label:
                dt_YYYYMM = dt.datetime(int(YYYY), int(MM), int(1))
                dt_YYYYMM_1 = dt_YYYYMM - dt.timedelta(days=28)
                YYYY_1, MM_1 = str(dt_YYYYMM_1).split('-')[0:2]
                TE_PRCT_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GPRCT*' + YYYY_1 + '*.nc'))
                if not len(TE_PRCT_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GPRCT*' + YYYY_1 + '*.nc'))
                    quit()
                TE_PRCT_path = TE_PRCT_path_list[0]
                TE_PRCT_1 = TE_netCDF_loader(TE_PRCT_path, YYYY_1, MM_1, 'GPRCT')
                dt_YYYYMM_2 = dt_YYYYMM - dt.timedelta(days=59)
                YYYY_2, MM_2 = str(dt_YYYYMM_2).split('-')[0:2]
                TE_PRCT_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GPRCT*' + YYYY_2 + '*.nc'))
                if not len(TE_PRCT_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GPRCT*' + YYYY_2 + '*.nc'))
                    quit()
                TE_PRCT_path = TE_PRCT_path_list[0]
                TE_PRCT_2 = TE_netCDF_loader(TE_PRCT_path, YYYY_2, MM_2, 'GPRCT')
                TE_PRCT_3M = TE_PRCT + TE_PRCT_1 + TE_PRCT_2
                unit = '[mm/month]'
                print('TE_PRCT_3M = {0:.5f} {1}'.format(np.nanmean(TE_PRCT_3M), unit))
                save_tmp_image('TE_PRCT_3M', TE_PRCT_3M, YYYY + MM, unit)
            if 'TE_GDT' in channels_label:
                TE_GDT_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GDT*' + YYYY + '*.nc'))
                if not len(TE_GDT_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GDT*' + YYYY + '*.nc'))
                    quit()
                TE_GDT_path = TE_GDT_path_list[0]
                TE_GDT = TE_netCDF_loader(TE_GDT_path, YYYY, MM, 'GDT')
                unit = '[deg.C]'
                ylen, xlen = TE_GDT.shape
                print(TE_GDT_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_GDT = {0:.2f} {1}'.format(np.nanmean(TE_GDT), unit))
                save_tmp_image('TE_GDT', TE_GDT, YYYY + MM, unit)
            if 'Rh' in channels_label:
                TE_GDQ_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GDQ*' + YYYY + '*.nc'))
                if not len(TE_GDQ_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GDQ*' + YYYY + '*.nc'))
                    quit()
                TE_GDQ_path = TE_GDQ_path_list[0]
                TE_GDQ = TE_netCDF_loader(TE_GDQ_path, YYYY, MM, 'GDQ')
                unit = '[dimensionless]'
                ylen, xlen = TE_GDQ.shape
                print(TE_GDQ_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_GDQ = {0:.4f} {1}'.format(np.nanmean(TE_GDQ), unit))
                save_tmp_image('TE_GDQ', TE_GDQ, YYYY + MM, unit)
                if num == 0:
                    pres_path_FKQ = './anc/CRUJRA/pres/crujra*{0}*.nc'
                    path_pres = sorted(glob.glob(pres_path_FKQ.format(YYYY)))[0]
                    pres = dl.CRUJRA_netCDF_loader(path_pres, YYYY, MM, '15', '12', 'pres')
                    pres = pres / 100
                    pres = dl.left_right_switch(pres)
                    pres = cv2.resize(pres, (tgt_xlen, tgt_ylen))
                temp = TE_GDT
                svp = 6.11 * 10 ** (7.5 * temp / (237.3 + temp))
                vp = TE_GDQ * pres / (0.622 + TE_GDQ)
                RH = vp / svp * 100
                RH = np.where(RH > 100, 100, RH)
                unit = '[%]'
                print('averaged Rh = {0:.4f} {1}'.format(np.nanmean(RH), unit))
                save_tmp_image('Rh', RH, YYYY + MM, unit)
            if 'TE_ws' in channels_label:
                TE_GDU_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GDU*' + YYYY + '*.nc'))
                if not len(TE_GDU_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GDU*' + YYYY + '*.nc'))
                    quit()
                TE_GDU_path = TE_GDU_path_list[0]
                TE_GDU = TE_netCDF_loader(TE_GDU_path, YYYY, MM, 'GDU')
                unit = '[m/s]'
                ylen, xlen = TE_GDU.shape
                print(TE_GDU_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_GDU = {0:.2f} {1}'.format(np.nanmean(TE_GDU), unit))
                print('averaged abs TE_GDU = {0:.2f} {1}'.format(np.nanmean(np.abs(TE_GDU)), unit))
                save_tmp_image('TE_GDU', TE_GDU, YYYY + MM, unit)
                TE_GDV_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GDV*' + YYYY + '*.nc'))
                if not len(TE_GDV_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GDV*' + YYYY + '*.nc'))
                    quit()
                TE_GDV_path = TE_GDV_path_list[0]
                TE_GDV = TE_netCDF_loader(TE_GDV_path, YYYY, MM, 'GDV')
                unit = '[m/s]'
                ylen, xlen = TE_GDV.shape
                print(TE_GDV_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_GDV = {0:.2f} {1}'.format(np.nanmean(TE_GDV), unit))
                print('averaged abs TE_GDV = {0:.2f} {1}'.format(np.nanmean(np.abs(TE_GDV)), unit))
                save_tmp_image('TE_GDV', TE_GDV, YYYY + MM, unit)
                TE_ws = np.sqrt(TE_GDV * TE_GDV + TE_GDU * TE_GDU)
                print('averaged TE_ws = {0:.2f} {1}'.format(np.nanmean(TE_ws), unit))
                save_tmp_image('TE_ws', TE_ws, YYYY + MM, unit)
            if 'TE_ET' in channels_label:
                TE_EBFLX_path_list = sorted(glob.glob('./anc/TE/monthly/*/*EBFLX*' + YYYY + '*.nc'))
                if not len(TE_EBFLX_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*EBFLX*' + YYYY + '*.nc'))
                    quit()
                TE_EBFLX_path = TE_EBFLX_path_list[0]
                TE_EBFLX = TE_netCDF_loader(TE_EBFLX_path, YYYY, MM, 'EBFLX')
                unit = '[mm/month]'
                ylen, xlen = TE_EBFLX.shape
                print(TE_EBFLX_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_EBFLX = {0:.4f} {1}'.format(np.nanmean(TE_EBFLX), unit))
                save_tmp_image('TE_EBFLX', TE_EBFLX, YYYY + MM, unit)
                TE_EBSUB_path_list = sorted(glob.glob('./anc/TE/monthly/*/*EBSUB*' + YYYY + '*.nc'))
                if not len(TE_EBSUB_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*EBSUB*' + YYYY + '*.nc'))
                    quit()
                TE_EBSUB_path = TE_EBSUB_path_list[0]
                TE_EBSUB = TE_netCDF_loader(TE_EBSUB_path, YYYY, MM, 'EBSUB')
                unit = '[mm/month]'
                ylen, xlen = TE_EBSUB.shape
                print(TE_EBSUB_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_EBSUB = {0:.4f} {1}'.format(np.nanmean(TE_EBSUB), unit))
                save_tmp_image('TE_EBSUB', TE_EBSUB, YYYY + MM, unit)
                TE_EIFLX_path_list = sorted(glob.glob('./anc/TE/monthly/*/*EIFLX*' + YYYY + '*.nc'))
                if not len(TE_EIFLX_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*EIFLX*' + YYYY + '*.nc'))
                    quit()
                TE_EIFLX_path = TE_EIFLX_path_list[0]
                TE_EIFLX = TE_netCDF_loader(TE_EIFLX_path, YYYY, MM, 'EIFLX')
                unit = '[mm/month]'
                ylen, xlen = TE_EIFLX.shape
                print(TE_EIFLX_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_EIFLX = {0:.4f} {1}'.format(np.nanmean(TE_EIFLX), unit))
                save_tmp_image('TE_EIFLX', TE_EIFLX, YYYY + MM, unit)
                TE_EISUB_path_list = sorted(glob.glob('./anc/TE/monthly/*/*EISUB*' + YYYY + '*.nc'))
                if not len(TE_EISUB_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*EISUB*' + YYYY + '*.nc'))
                    quit()
                TE_EISUB_path = TE_EISUB_path_list[0]
                TE_EISUB = TE_netCDF_loader(TE_EISUB_path, YYYY, MM, 'EISUB')
                unit = '[mm/month]'
                ylen, xlen = TE_EISUB.shape
                print(TE_EISUB_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_EISUB = {0:.4f} {1}'.format(np.nanmean(TE_EISUB), unit))
                save_tmp_image('TE_EISUB', TE_EISUB, YYYY + MM, unit)
                TE_ETFLX_path_list = sorted(glob.glob('./anc/TE/monthly/*/*ETFLX*' + YYYY + '*.nc'))
                if not len(TE_ETFLX_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*ETFLX*' + YYYY + '*.nc'))
                    quit()
                TE_ETFLX_path = TE_ETFLX_path_list[0]
                TE_ETFLX = TE_netCDF_loader(TE_ETFLX_path, YYYY, MM, 'ETFLX')
                unit = '[mm/month]'
                ylen, xlen = TE_ETFLX.shape
                print(TE_ETFLX_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_ETFLX = {0:.4f} {1}'.format(np.nanmean(TE_ETFLX), unit))
                save_tmp_image('TE_ETFLX', TE_ETFLX, YYYY + MM, unit)
                TE_ET = TE_ETFLX + TE_EIFLX + TE_EISUB + TE_EBFLX + TE_EBSUB
                print('averaged TE_ET = {0:.4f} {1}'.format(np.nanmean(TE_ET), unit))
                save_tmp_image('TE_ET', TE_ET, YYYY + MM, unit)
                valid_area = np.where(TE_ET > -999, 1, np.nan)
            if 'TE_GLW' in channels_label:
                TE_GLW_path_list = sorted(glob.glob('./anc/TE/monthly/*/*GLWtot*' + YYYY + '*.nc'))
                if not len(TE_GLW_path_list) > 0:
                    print('Not found :{0}'.format('./anc/TE/monthly/*/*GLWtot*' + YYYY + '*.nc'))
                    quit()
                TE_GLW_path = TE_GLW_path_list[0]
                TE_GLW = TE_netCDF_loader(TE_GLW_path, YYYY, MM, 'GLWtot')
                unit = '[kg/m^2]'
                ylen, xlen = TE_GLW.shape
                print(TE_GLW_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged TE_GLW = {0:.4f} {1}'.format(np.nanmean(TE_GLW), unit))
                save_tmp_image('TE_GLW', TE_GLW, YYYY + MM, unit)
            if 'GS_SPI' in channels_label:
                GS_SPI_path_list = sorted(glob.glob('./anc/GSMaP/SPI/*/*' + YYYY + MM + '*.dat'))
                if not len(GS_SPI_path_list) > 0:
                    print('Not found :{0}'.format('./anc/GSMaP/SPI/*/*' + YYYY + MM + '*.dat'))
                    quit()
                GS_SPI_path = GS_SPI_path_list[0]
                GS_SPI = GS_dat_loader(GS_SPI_path)
                GS_SPI = cv2.resize(GS_SPI, (tgt_xlen, tgt_ylen))
                unit = '[dimensionless]'
                ylen, xlen = GS_SPI.shape
                print(GS_SPI_path_list)
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged GS_SPI  = {0:.2f} {1}'.format(np.nanmean(GS_SPI), unit))
                print('averaged abs GS_SPI = {0:.2f} {1}'.format(np.nanmean(np.abs(GS_SPI)), unit))
                save_tmp_image('GS_SPI', GS_SPI, YYYY + MM, unit)
            if 'DEM' in channels_label:
                DEM = DEM_loader('anc/dem_eqr/ASTGTM2_elv_N90E000_07200_03601_le')
                unit = '[m]'
                DEM_org = DEM
                ylen, xlen = DEM.shape
                print('x{0} y{1}'.format(xlen, ylen))
                DEM = cv2.resize(DEM, (tgt_xlen, tgt_ylen)).astype(float)
                print('averaged DEM = {0:.2f} {1}'.format(np.nanmean(DEM), unit))
                save_tmp_image('DEM', DEM, YYYY + MM, unit)
            if 'SLOPE' in channels_label:
                DEM_org_EQA = ge.EQR2EQA(DEM_org)
                DEM_org_EQA = np.where(DEM_org_EQA < 0, 0, DEM_org_EQA)
                m_per_px = 2 * np.pi * 6137 * 1000 / DEM_org_EQA.shape[1]
                dx, dy = np.gradient(DEM_org_EQA, m_per_px, m_per_px)
                slope_rad_EQA = np.arctan(np.sqrt(dx ** 2 + dy ** 2))
                slope_deg_EQA = slope_rad_EQA * 180.0 / np.pi
                slope_deg_EQR = ge.EQA2EQR(slope_deg_EQA)
                SLOPE = cv2.resize(slope_deg_EQR, (tgt_xlen, tgt_ylen)).astype(float)
                SLOPE = dl.left_right_switch(SLOPE)
                unit = '[deg.]'
                print('averaged SLOPE = {0:.2f} {1}'.format(np.nanmean(SLOPE), unit))
                save_tmp_image('SLOPE', SLOPE, YYYY + MM, unit)
            if 'FAO_GSOC' in channels_label:
                if num == 0:
                    FAO_GSOC_path_list = sorted(glob.glob('anc/carbonmap/*tif'))
                    if not len(FAO_GSOC_path_list) > 0:
                        print('Not found :{0}'.format('anc/carbonmap/*tif'))
                        quit()
                    FAO_GSOC_path = FAO_GSOC_path_list[0]
                    info = subprocess.run(['gdalinfo', FAO_GSOC_path], capture_output=True, text=True).stdout.split('\n')
                    FAO_GSOC = tiff_loader(FAO_GSOC_path, info)
                    ylen, xlen = FAO_GSOC.shape
                    print('x{0} y{1}'.format(xlen, ylen))
                    FAO_GSOC = cv2.resize(FAO_GSOC, (tgt_xlen, tgt_ylen))
                    FAO_GSOC = left_right_switch(FAO_GSOC)
                unit = '[ton/ha]'
                print('Soil organic carbon mass = {0:.2f} {1}'.format(np.nanmean(FAO_GSOC), unit))
                save_tmp_image('FAO_GSOC', FAO_GSOC, YYYY + MM, unit)
            if 'GDP' in channels_label:
                gdp_file_name = './anc/GDP_map/GDP_PPP_1990_2015_5arcmin_v2.nc'
                if num == 0:
                    GDP_path_list = sorted(glob.glob(gdp_file_name))
                    if not len(GDP_path_list) > 0:
                        print('Not found :{0}'.format(gdp_file_name))
                        quit()
                    GDP_path = GDP_path_list[0]
                    GDP = GDP_netCDF_loader(GDP_path, YYYY, MM, 'GDP_PPP')
                    ylen, xlen = GDP.shape
                    print(GDP_path_list)
                    print('x{0} y{1}'.format(xlen, ylen))
                    GDP = cv2.resize(GDP, (tgt_xlen, tgt_ylen))
                    GDP = left_right_switch(GDP)
                unit = '[US dollar (2011)]'
                print('averaged GDP  = {0:.2f} {1}'.format(np.nanmean(GDP), unit))
                save_tmp_image('GDP', GDP, YYYY + MM, unit)
            if 'DIST_URBAN' in channels_label:
                DIST_URBAN_file_name = './anc/population/worldpop/distance_to_urban_1440_720_city400.npy'
                if num == 0:
                    DIST_URBAN_path_list = sorted(glob.glob(DIST_URBAN_file_name))
                    if not len(DIST_URBAN_path_list) > 0:
                        print('Not found :{0}'.format(DIST_URBAN_file_name))
                        quit()
                    DIST_URBAN_path = DIST_URBAN_path_list[0]
                    DIST_URBAN = np.load(DIST_URBAN_path)
                    ylen, xlen = DIST_URBAN.shape
                    print(DIST_URBAN_path_list)
                    print('x{0} y{1}'.format(xlen, ylen))
                    DIST_URBAN = cv2.resize(DIST_URBAN, (tgt_xlen, tgt_ylen))
                unit = '[km]'
                print('averaged DIST_URBAN  = {0:.2f} {1}'.format(np.nanmean(DIST_URBAN), unit))
                save_tmp_image('DIST_URBAN', DIST_URBAN, YYYY + MM, unit)
            if 'POP' in channels_label:
                POP_path = './anc/population/worldpop/population_density_1440_720.npy'
                POP = np.load(POP_path)
                POP = np.where(POP > 0, POP, 0)
                POP = cv2.resize(POP, (tgt_xlen, tgt_ylen))
                POP = dl.left_right_switch(POP)
                name = 'P_D'
                title = 'Population density: P$_{D}$'
                unit = '[km$^{-2}$]'
                label = name + unit
                clim = (0, 1000)
                save_tmp_image('POP', POP, YYYY + MM, unit)
            if 'NINO3' in channels_label:
                NINO3_all = np.genfromtxt('./anc/ELNINO/NINO3_1949-2023.txt', 'str')
                YYYY_list_NINO = list(NINO3_all[:, 0])
                idx_NINO = YYYY_list_NINO.index(YYYY)
                NINO3 = float(NINO3_all[idx_NINO, int(MM)])
                NINO3 = np.full((tgt_ylen, tgt_xlen), NINO3)
            if 'NINOWEST' in channels_label:
                NINOWEST_all = np.genfromtxt('./anc/ELNINO/NINOWEST_1949-2023.txt', 'str')
                YYYY_list_NINO = list(NINOWEST_all[:, 0])
                idx_NINO = YYYY_list_NINO.index(YYYY)
                NINOWEST = float(NINOWEST_all[idx_NINO, int(MM)])
                NINOWEST = np.full((tgt_ylen, tgt_xlen), NINOWEST)
            if 'IOBW' in channels_label:
                IOBW_all = np.genfromtxt('./anc/ELNINO/IOBW_1949-2023.txt', 'str')
                YYYY_list_NINO = list(IOBW_all[:, 0])
                idx_NINO = YYYY_list_NINO.index(YYYY)
                IOBW = float(IOBW_all[idx_NINO, int(MM)])
                IOBW = np.full((tgt_ylen, tgt_xlen), IOBW)
            if 'KBDI' in channels_label:
                KBDI_path_list = sorted(glob.glob('./anc/KBDI/output/' + YYYY + MM + '/KBDI_inch_' + YYYY + MM + '*.npy'))
                if not len(KBDI_path_list) > 0:
                    print('Not found :{0}'.format('./anc/KBDI/output/' + YYYY + MM + '/KBDI_inch_' + YYYY + MM + '*.npy'))
                    quit()
                KBDI_day_list = []
                for DD in range(1, monthly_day_counts + 1):
                    KBDI_path = KBDI_path_list[DD - 1]
                    KBDI_day = np.load(KBDI_path)
                    KBDI_day_list.append(KBDI_day)
                KBDI = np.nanmean(KBDI_day_list, axis=0)
                KBDI = cv2.resize(KBDI, (tgt_xlen, tgt_ylen))
                KBDI *= valid_area
                KBDI_clim = np.load('./anc/KBDI_climate/climate_{0}.npy'.format(MM))
                KBDI_clim = cv2.resize(KBDI_clim, (tgt_xlen_test, tgt_ylen_test))
                KBDI_anom = KBDI - KBDI_clim
                unit = '[inch/100]'
                ylen, xlen = KBDI.shape
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged KBDI = {0:.4f} {1}'.format(np.nanmean(KBDI), unit))
                save_tmp_image('KBDI', KBDI, YYYY + MM, unit)
            if 'FDI_VPD' in channels_label:
                FDI_VPD_path_list = sorted(glob.glob('./anc/FDI_VPD/output/' + YYYY + MM + '/FDI_VPD_' + YYYY + MM + '*.npy'))
                if not len(FDI_VPD_path_list) > 0:
                    print('Not found :{0}'.format('./anc/FDI_VPD/output/' + YYYY + MM + '/FDI_VPD_' + YYYY + MM + '*.npy'))
                    quit()
                FDI_VPD_day_list = []
                for DD in range(1, monthly_day_counts + 1):
                    FDI_VPD_path = FDI_VPD_path_list[DD - 1]
                    FDI_VPD_day = np.load(FDI_VPD_path)
                    FDI_VPD_day_list.append(FDI_VPD_day)
                FDI_VPD = np.nanmean(FDI_VPD_day_list, axis=0)
                FDI_VPD = cv2.resize(FDI_VPD, (tgt_xlen, tgt_ylen))
                FDI_VPD *= valid_area
                FDI_VPD_clim = np.load('./anc/FDI_VPD_climate/climate_{0}.npy'.format(MM))
                FDI_VPD_clim = cv2.resize(FDI_VPD_clim, (tgt_xlen_test, tgt_ylen_test))
                FDI_VPD_anom = FDI_VPD - FDI_VPD_clim
                unit = '[dimensionless]'
                ylen, xlen = FDI_VPD.shape
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged FDI_VPD = {0:.4f} {1}'.format(np.nanmean(FDI_VPD), unit))
                save_tmp_image('FDI_VPD', FDI_VPD, YYYY + MM, unit)
            if 'FWI' in channels_label:
                FWI_path_list = sorted(glob.glob('./anc/FireWeatherIndex/output/' + YYYY + MM + '/FWI_' + YYYY + MM + '*.npy'))
                if not len(FWI_path_list) > 0:
                    print('Not found :{0}'.format('./anc/FireWeatherIndex/output/' + YYYY + MM + '/FWI_' + YYYY + MM + '*.npy'))
                    quit()
                FWI_day_list = []
                for DD in range(1, monthly_day_counts + 1):
                    FWI_path = FWI_path_list[DD - 1]
                    FWI_day = np.load(FWI_path)
                    FWI_day_list.append(FWI_day)
                FWI = np.nanmean(FWI_day_list, axis=0)
                FWI = cv2.resize(FWI, (tgt_xlen, tgt_ylen))
                FWI *= valid_area * BARE_ART_mask
                FWI_clim = np.load('./anc/FireWeatherIndex_climate/climate_{0}.npy'.format(MM))
                FWI_clim = cv2.resize(FWI_clim, (tgt_xlen_test, tgt_ylen_test))
                FWI_anom = FWI - FWI_clim
                unit = '[dimensionless]'
                ylen, xlen = FWI.shape
                print('x{0} y{1}'.format(xlen, ylen))
                print('averaged FWI = {0:.4f} {1}'.format(np.nanmean(FWI), unit))
                save_tmp_image('FWI', FWI, YYYY + MM, unit)
            lat_list = np.linspace(90, -90, tgt_ylen)
            lon_list = np.linspace(-180, 180, tgt_xlen)
            LON, LAT = np.meshgrid(lon_list, lat_list)
            LON = left_right_switch(LON)
            LAT = left_right_switch(LAT)
            GFED = GFED * np.cos(LAT * np.pi / 180.0)
            KBDI *= valid_area * BARE_ART_mask
            FDI_VPD *= valid_area * BARE_ART_mask
            FWI *= valid_area * BARE_ART_mask
            X_list.append([KBDI, FDI_VPD, FWI])
            Y_list.append(GFED)
            dataset_YYYYMM_list.append(YYYY + MM)
            num += 1
    return (X_list, Y_list, dataset_YYYYMM_list, basis_regions, LAT)

def img_resizing(data, ratio):
    data = cv2.resize(data, dsize=None, fx=ratio, fy=ratio)
    return data

def region_cut(data, basis_regions, i):
    region_area = np.where(basis_regions == i, 1, np.nan)
    data_i = data * region_area
    data_i = img_resizing(data_i, minimize_rate)
    return data_i

def X_list_region_cut(X_list, basis_regions, i):
    print(np.array(X_list).shape)
    X_list_new = []
    for X in X_list:
        img_new_list = []
        for n, img in enumerate(X):
            img_new = region_cut(img, basis_regions, i)
            img_new_list.append(img_new)
        X_list_new.append(img_new_list)
    return X_list_new

def Y_list_region_cut(Y_list, basis_regions, i):
    print(np.array(Y_list).shape)
    Y_list_new = []
    for Y in Y_list:
        img_new_list = []
        img_new = region_cut(Y, basis_regions, i)
        Y_list_new.append(img_new)
    return Y_list_new
if not os.path.exists('images/'):
    os.mkdir('images/')
if not os.path.exists(output_path):
    os.mkdir(output_path)
if not os.path.exists(model_path):
    os.mkdir(model_path)
if not os.path.exists(output_path + 'prediction'):
    os.mkdir(output_path + 'prediction')
if not os.path.exists(output_path + 'prediction/txt'):
    os.mkdir(output_path + 'prediction/txt')
if not os.path.exists(output_path + 'prediction/stat_calc'):
    os.mkdir(output_path + 'prediction/stat_calc')
if not os.path.exists(output_path + 'train_process'):
    os.mkdir(output_path + 'train_process')
if not os.path.exists(output_path + 'input'):
    os.mkdir(output_path + 'input')
if not os.path.exists(output_path + 'train_process/not_normalized/'):
    os.mkdir(output_path + 'train_process/not_normalized/')

def nan_delete(X_list, Y_list):
    X_list_new = []
    Y_list_new = []
    for X, Y in zip(X_list, Y_list):
        n = 0
        for X_i in X:
            if n == 0:
                nanplace = np.isnan(X_i)
            else:
                nanplace += np.isnan(X_i)
            n += 1
        nanplace += np.isnan(Y)
        X_ = []
        for X_i in X:
            X_i = X_i[~nanplace]
            X_.append(X_i)
        Y = Y[~nanplace]
        X_list_new.append(X_)
        Y_list_new.append(Y)
    return (X_list_new, Y_list_new)

def inputdata_display(data_list, name):
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.figsize'] = [7, 4]
    plt.rcParams['figure.subplot.top'] = 0.9
    plt.rcParams['figure.subplot.bottom'] = 0.1
    plt.rcParams['figure.subplot.right'] = 0.95
    plt.rcParams['figure.subplot.left'] = 0.05
    fig = plt.figure()
    axes = []
    tate = 2
    yoko = int(len(data_list) / 2 + 0.5)
    print('\n*** display input: {0}'.format(name))
    for i, data in enumerate(data_list):
        print(channels_label[i], np.nanmin(data), np.nanmax(data))
        axes.append(fig.add_subplot(tate, yoko, i + 1))
        plt.imshow(data)
        plt.colorbar()
        plt.xlabel(channels_label[i], labelpad=-12)
        plt.yticks(rotation=90)
        plt.xticks(color='None')
        plt.yticks(color='None')
        plt.grid(False)
    fname = 'input_' + name + '.png'
    plt.savefig(output_path + 'input/' + fname, dpi=512, facecolor='white')
    plt.close()

def normalize(image, i):
    mean = np.nanmean(image)
    std = np.nanstd(image)
    image = (image - mean) / std
    string_norm = 'if channels_label[i]=="{0}":mean,std = {1:.5e},{2:.5e}\n'.format(channels_label[i], mean, std)
    f1.write(string_norm)
    return image.astype('float32')

def normalize_list(X_list):
    X_list_new = []
    for X in X_list:
        img_new_list = []
        for i, img in enumerate(X):
            img_new = normalize(img, i)
            img_new_list.append(img_new)
        X_list_new.append(img_new_list)

def mean_std_return(i):
    if channels_label[i] == 'SGLI_AGB':
        mean, std = (54.4355, 97.0371)
    if channels_label[i] == 'SGLI_LST':
        mean, std = (279.817, 23.0539)
    if channels_label[i] == 'SGLI_NDVI':
        mean, std = (0.233973, 0.316362)
    if channels_label[i] == 'SGLI_SICE':
        mean, std = (0.180764, 0.361804)
    if channels_label[i] == 'SGLI_SWR':
        mean, std = (216.642, 90.1964)
    if channels_label[i] == 'SGLI_ET':
        mean, std = (20.4, 35.7132)
    if channels_label[i] == 'GS_SPI':
        mean, std = (59.6037, 49.5858)
    if channels_label[i] == 'TE_SSRD':
        mean, std = (10.627, 9.35807)
    if channels_label[i] == 'TE_GDT':
        mean, std = (2.33845, 19.816)
    if channels_label[i] == 'TE_PRCT':
        mean, std = (54.4403, 99.2645)
    if channels_label[i] == 'TE_PRCT_anom':
        mean, std = (0.530052, 46.9431)
    if channels_label[i] == 'TE_GDQ':
        mean, std = (0.00575847, 0.0059475)
    if channels_label[i] == 'TE_ET':
        mean, std = (33.5122, 46.12)
    if channels_label[i] == 'TE_GLW':
        mean, std = (4798.08, 1407.86)
    if channels_label[i] == 'TE_ws':
        mean, std = (1.44668, 1.30319)
    if channels_label[i] == 'FAO_GSOC':
        mean, std = (59.6881, 49.4398)
    if channels_label[i] == 'DEM':
        mean, std = (576.523, 791.668)
    if channels_label[i] == 'GDP':
        mean, std = (22396400.0, 270186000.0)
    if channels_label[i] == 'NINO3':
        mean, std = (0, 0.873380574)
    if channels_label[i] == 'NINOWEST':
        mean, std = (0, 0.267891198)
    if channels_label[i] == 'IOBW':
        mean, std = (0, 0.240198425)
    if channels_label[i] == 'Rh':
        mean, std = (70.1206, 19.0856)
    if channels_label[i] == 'SLOPE':
        mean, std = (0.706912, 1.07766)
    if channels_label[i] == 'DIST_URBAN':
        mean, std = (488.371, 509.384)
    if channels_label[i] == 'POP':
        mean, std = (36.1273, 223.249)
    if channels_label[i] == 'LULC':
        mean, std = (10, 10)
    if channels_label[i] == 'KBDI':
        mean, std = (203.711, 252.051)
    if channels_label[i] == 'FDI_VPD':
        mean, std = (2.05309, 4.89843)
    if channels_label[i] == 'FWI':
        mean, std = (11.6308, 9.76016)
    if channels_label[i] == 'KBDI_anom':
        mean, std = (0, 96.3113)
    if channels_label[i] == 'FDI_VPD_anom':
        mean, std = (0, 5.19847)
    if channels_label[i] == 'FWI_anom':
        mean, std = (0, 3.63866)
    return (mean, std)

def self_normalize_list(X_list):
    X_list_new = []
    for X in X_list:
        img_new_list = []
        for i, img in enumerate(X):
            mean, std = mean_std_return(i)
            img_new = ((img - mean) / std).astype('float32')
            img_new_list.append(img_new)
        X_list_new.append(img_new_list)
    return X_list_new

def Y_normalize_list(Y_list):
    mean, std = (0.000576183, 0.0094987)
    print('mean={0:.5e}, std={1:.5e}'.format(mean, std))
    Y_list_new = ((np.array(Y_list) - mean) / std).astype('float32')
    return Y_list_new

def rev_Y_normalize_list(Y_list):
    mean, std = (0.000576183, 0.0094987)
    Y_list_new = (np.array(Y_list) * std + mean).astype('float32')
    return Y_list_new

def reg_model_LSTM():
    print(past_month_num, dim)
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(past_month_num, dim)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model

def plotting_history(fit, name):
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.figsize'] = [5, 5]
    plt.rcParams['figure.subplot.top'] = 0.92
    plt.rcParams['figure.subplot.bottom'] = 0.15
    plt.rcParams['figure.subplot.right'] = 0.96
    plt.rcParams['figure.subplot.left'] = 0.15

    def plot_history_loss(fit):
        axL.plot(fit.history['loss'], label='loss for training')
        axL.plot(fit.history['val_loss'], label='loss for validation')
        axL.set_title('model loss')
        axL.set_xlabel('epoch')
        axL.set_ylabel('loss')
        axL.legend(loc='upper right')

    def plot_history_acc(fit):
        axR.plot(fit.history['accuracy'], label='acc for training')
        axR.plot(fit.history['val_accuracy'], label='acc for validation')
        axR.set_title('model accuracy')
        axR.set_xlabel('epoch')
        axR.set_ylabel('accuracy')
        axR.legend(loc='upper right')
    fig, axL = plt.subplots(ncols=1, figsize=(5, 5))
    plot_history_loss(fit)
    fname = 'history_{0}_ch{1}_N{2}.png'.format(name, len(channels), len(X))
    if normalize_switch == 1:
        fig.savefig(output_path + 'train_process/' + fname, dpi=128, facecolor='white')
    else:
        fig.savefig(output_path + 'train_process/not_normalized/' + fname, dpi=128, facecolor='white')
    plt.close()

def get_biome_type_regions():
    GFED_regions = np.load(GFED_regions_path)
    GFED_regions = dl.left_right_switch(GFED_regions)
    print('GFED_regions : x{0} y{1}'.format(GFED_regions.shape[0], GFED_regions.shape[1]))
    LC = np.load(LC_path)
    LC = dl.left_right_switch(LC)
    print('LC : x{0} y{1}'.format(LC.shape[0], LC.shape[1]))
    biome_type = np.where((LC >= 11) & (LC <= 15) & (GFED_regions >= 1) & (GFED_regions <= 14), 4, -1)
    biome_type = np.where((LC >= 16) & (LC <= 18) & (GFED_regions >= 1) & (GFED_regions <= 14), 6, biome_type)
    biome_type = np.where((LC >= 19) & (LC <= 23) & (GFED_regions >= 1) & (GFED_regions <= 14), 0, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 1), 1, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 2), 2, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 3), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 4), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 5), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 6), 2, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 7), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 8), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 9), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 10), 1, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 11), 2, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 12), 3, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 13), 5, biome_type)
    biome_type = np.where((LC >= 1) & (LC <= 10) & (GFED_regions == 14), 2, biome_type)
    region_name_label = '0: No biome 1:Boreal forest 2:Temperate forest 3:Tropical forest 4:Savanna 5:Peat 6:Agriculture'
    biome_type, biome_type_fraction = dl.resize_with_one_hot(biome_type, (tgt_ylen, tgt_xlen))
    nan_area = np.where(biome_type >= 0, 1, np.nan)
    if not os.path.exists('tmp_data/biome_type/'):
        os.mkdir('tmp_data/biome_type/')
    print('biome_type_fraction: shape', biome_type_fraction.shape)
    print('biome_type: shape', biome_type.shape)
    plt.imshow(biome_type)
    plt.colorbar()
    plt.savefig('tmp_data/biome_type/' + 'biome_type')
    plt.close()
    plt.imshow(biome_type_fraction[:, :, 0])
    plt.colorbar()
    plt.savefig('tmp_data/biome_type/' + 'biome_type_fraction')
    plt.close()
    unique_elements, inverse_indices = np.unique(biome_type, return_inverse=True)
    max_indices = np.argmax(biome_type_fraction, axis=2)
    max_values = np.max(biome_type_fraction, axis=2)
    biome_type_th = np.where(max_values >= fraction_th, unique_elements[max_indices], np.nan)
    plt.imshow(biome_type_th)
    plt.title('biome_type_th {0}'.format(fraction_th))
    plt.colorbar()
    plt.savefig('tmp_data/biome_type/' + 'biome_type_th_{0}.png'.format(fraction_th))
    plt.close()
    biome_type_th_without_nan = biome_type_th[~np.isnan(biome_type_th)]
    print(unique_elements)
    plt.hist(biome_type_th_without_nan, bins=np.arange(np.nanmin(unique_elements) - 0.5, np.nanmax(unique_elements) + 1.5, 1), edgecolor='black', align='mid')
    plt.xticks(range(-np.nanmin(unique_elements), np.nanmax(unique_elements) + 1))
    plt.title('Histogram of biome_type_th {0}'.format(fraction_th))
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.ylim(0, 600)
    plt.savefig('tmp_data/biome_type/' + 'biome_type_th_hist_{0}.png'.format(fraction_th))
    plt.close()
    biome_type = biome_type_th
    biome_type = np.where(biome_type == -1, np.nan, biome_type)
    latlon = (-180, 180, -90, 90)
    ROI_lat = None
    ROI_lon = None
    delta_deg = 30
    clim = None
    label = 'Biome Type'
    title = region_name_label
    cmap = 'jet'
    fname = 'tmp_data/biome_type/' + '11_biome_type_{0}.png'.format(fraction_th)
    dl.EQR_plotting(dl.left_right_switch(biome_type), latlon, ROI_lat, ROI_lon, delta_deg, clim, label, title, cmap, fname)
    latlon = (-180, 180, -90, 90)
    ROI_lat = None
    ROI_lon = None
    delta_deg = 30
    clim = None
    label = 'Land Cover Map'
    title = None
    cmap = 'jet'
    fname = 'tmp_data/biome_type/' + '11_LandCover.png'
    dl.EQR_plotting(dl.left_right_switch(LC), latlon, ROI_lat, ROI_lon, delta_deg, clim, label, title, cmap, fname)
    latlon = (-180, 180, -90, 90)
    ROI_lat = None
    ROI_lon = None
    delta_deg = 30
    clim = None
    label = 'GFED region map'
    title = None
    cmap = 'tab20'
    fname = 'tmp_data/biome_type/' + '11_GFED_regions.png'
    dl.EQR_plotting(dl.left_right_switch(np.where(GFED_regions > 0, GFED_regions, np.nan)), latlon, ROI_lat, ROI_lon, delta_deg, clim, label, title, cmap, fname)
    a
    return (biome_type, biome_type_fraction, nan_area)

def LSTM_reshaper(X_list, Y_list, num, YYYYMM_list):
    X_list_LSTM = []
    Y_list_LSTM = []
    if num > len(X_list):
        print('Please set valid num < len(X_list)')
        quit()
    print('LSTM reshaping ...')
    for i in range(0, len(X_list) - num + 1):
        print('---{0}---'.format(YYYYMM_list[i + num - 1]))
        print(YYYYMM_list[i:i + num])
        X_list_i = X_list[i:i + num]
        print('X', X_list_i.shape)
        A, B, C = X_list_i.shape
        X_list_i = X_list_i.transpose((2, 0, 1))
        X_list_i = X_list_i.reshape(C, A, B)
        print('X', X_list_i.shape)
        Y_list_i = Y_list[i + num - 1]
        print('Y', Y_list_i.shape)
        X_list_LSTM.extend(X_list_i)
        Y_list_LSTM.extend(Y_list_i)
    print('done!')
    return (X_list_LSTM, Y_list_LSTM)

def LSTM_reshaper_test(X_list, Y_list, num, YYYYMM_list, k):
    if num > len(X_list):
        print('Please set valid num < len(X_list)')
        quit()
    print('LSTM reshaping ...')
    i = k
    YYYYMM = YYYYMM_list[i + num - 1]
    print('---{0}---'.format(YYYYMM))
    print(YYYYMM_list[i:i + num])
    X_list_i = X_list[i:i + num]
    print('X', X_list_i.shape)
    A, B, C, D = X_list_i.shape
    X_list_i = X_list_i.reshape(A, B, C * D)
    X_list_i = X_list_i.transpose((2, 0, 1))
    X_list_i = X_list_i.reshape(C * D, A, B)
    print('X', X_list_i.shape)
    Y_list_i = Y_list[i + num - 1]
    print('Y', Y_list_i.shape)
    X_list_LSTM = X_list_i
    Y_list_LSTM = Y_list_i
    print('done!')
    return (X_list_LSTM, Y_list_LSTM, YYYYMM)
if train_mode == 1:
    print('Loading LULC')
    LULC_path = sorted(glob.glob('./anc/LC_GLC2000/LC_720_320.npy'))[0]
    LULC = np.load(LULC_path)
    LULC = dl.left_right_switch(LULC)
    ylen, xlen = LULC.shape
    print('x{0} y{1}'.format(xlen, ylen))
    unit = '[dimenhusionless]'
    print(LULC.dtype)
    LULC, LULC_fraction = dl.resize_with_one_hot(LULC, (tgt_ylen, tgt_xlen))
    BARE_ART_mask = np.where((LULC == 19) | (LULC == 21) | (LULC == 22), np.nan, 1)
    plt.imshow(BARE_ART_mask)
    plt.savefig('BARE_ART_mask')
    plt.close()
    biome_type_regions, biome_type_fraction, nan_area = get_biome_type_regions()
    X_list_global, Y_list_global, dataset_YYYYMM_list, basis_regions, LAT = dataset_creator(train_YYYY_list, tgt_xlen, tgt_ylen)
    i_start = 0
    i_end = 7
    for i in range(i_start, i_end):
        if i == 0:
            region_name = 'no biome'
            continue
        if i == 1:
            region_name = 'Boreal forest'
            KBDI_max, FDI_VPD_max, FWI_max = (300, 45, 20)
        if i == 2:
            region_name = 'Temperate forest'
            KBDI_max, FDI_VPD_max, FWI_max = (800, 60, 50)
        if i == 3:
            region_name = 'Tropical forest'
            KBDI_max, FDI_VPD_max, FWI_max = (800, 75, 50)
        if i == 4:
            region_name = 'Savanna'
            KBDI_max, FDI_VPD_max, FWI_max = (800, 30, 60)
        if i == 5:
            region_name = 'Peat'
            KBDI_max, FDI_VPD_max, FWI_max = (800, 75, 25)
        if i == 6:
            region_name = 'Agriculture'
            KBDI_max, FDI_VPD_max, FWI_max = (800, 45, 70)
        if i == 99:
            region_name = 'Global'
        print('\n* {0}/{1} : {2} *'.format(i, i_end - i_start - 1, region_name))
        if calc_norm_param_switch == 1 or region_cut_switch == 0:
            X_list = X_list_global
            Y_list = Y_list_global
        else:
            X_list = X_list_region_cut(X_list_global, biome_type_regions, i)
            Y_list = Y_list_region_cut(Y_list_global, biome_type_regions, i)
        print('Num of X_list', len(X_list), np.array(X_list).shape)
        X_list = np.array(X_list)
        if len(channels_label) >= 3:
            X_list[:, 0, :, :] = np.clip(X_list[:, 0, :, :], 0, KBDI_max)
            X_list[:, 1, :, :] = np.clip(X_list[:, 1, :, :], 0, FDI_VPD_max)
            X_list[:, 2, :, :] = np.clip(X_list[:, 2, :, :], 0, FWI_max)
        elif len(channels_label) == 1:
            if 'KBDI' in channels_label:
                X_list[:, 0, :, :] = np.clip(X_list[:, 0, :, :], 0, KBDI_max)
            if 'FDI_VPD' in channels_label:
                X_list[:, 0, :, :] = np.clip(X_list[:, 0, :, :], 0, FDI_VPD_max)
            if 'FWI' in channels_label:
                X_list[:, 0, :, :] = np.clip(X_list[:, 0, :, :], 0, FWI_max)
        X_list_org = X_list
        if normalize_switch == 1:
            if calc_norm_param_switch == 1:
                f1 = open('normalize_parameters.txt', 'w')
                normalize_list(X_list)
                f1.close()
            X_list = self_normalize_list(X_list)
            Y_list = Y_normalize_list(Y_list)
            print('Normalizing...')
        for X, YYYYMM in zip(X_list, dataset_YYYYMM_list):
            inputdata_display(X, YYYYMM + '_' + region_name[0:4])
        X_list = np.array(X_list)
        Y_list = np.array(Y_list)
        print('Num of X_list', len(X_list), X_list.shape)
        print('Num of Y_list', len(Y_list), Y_list.shape)
        X_list_nandelete, Y_list_nandelete = nan_delete(X_list, Y_list)
        X_list_nandelete = np.array(X_list_nandelete)
        Y_list_nandelete = np.array(Y_list_nandelete)
        print('Num of X_list_nandelete', len(X_list_nandelete), X_list_nandelete.shape)
        print('Num of Y_list_nandelete', len(Y_list_nandelete), Y_list_nandelete.shape)
        X_list_nandelete, Y_list_nandelete = LSTM_reshaper(X_list_nandelete, Y_list_nandelete, past_month_num, dataset_YYYYMM_list)
        print('DEBUG train 1pixel')
        print(np.array(X_list_nandelete).shape)
        print(np.array(X_list_nandelete)[0, :, :])
        print(np.array(X_list_nandelete)[0, :, :].shape)
        print('\n*** Shaping ***')
        train_X = np.array(X_list_nandelete)
        train_Y = np.array(Y_list_nandelete)
        print('np.nanmin(train_Y)', np.nanmin(train_Y), len(np.where(train_Y == np.nanmin(train_Y))[0]))
        print('np.nanmax(train_Y)', np.nanmax(train_Y))

        def sample_data(train_X, train_Y, threshold, times):
            below_threshold_idx = np.where(train_Y <= threshold)[0]
            above_threshold_idx = np.where(train_Y > threshold)[0]
            n_below = len(below_threshold_idx)
            n_above = len(above_threshold_idx)
            if n_below < n_above:
                n_samples_below = n_below
                n_samples_above = min(n_above, times * n_below)
            else:
                n_samples_above = n_above
                n_samples_below = min(n_below, times * n_above)
            sampled_below_idx = np.random.choice(below_threshold_idx, size=n_samples_below, replace=False)
            sampled_above_idx = np.random.choice(above_threshold_idx, size=n_samples_above, replace=False)
            sampled_idx = np.concatenate([sampled_below_idx, sampled_above_idx])
            np.random.shuffle(sampled_idx)
            sampled_X = train_X[sampled_idx]
            sampled_Y = train_Y[sampled_idx]
            return (sampled_X, sampled_Y)
        train_X0, test_X0, train_Y0, test_Y0 = train_test_split(train_X, train_Y, test_size=0.2, random_state=7)
        print('num of train data', len(train_Y0))
        print('num of test data', len(test_Y0))
        print('...done!\n')
        train_X = np.array(train_X0[0:datalimit])
        train_Y = np.array(train_Y0[0:datalimit])
        print('train_X shape', train_X.shape)
        print('train_Y shape', train_Y.shape)
        test_X = np.array(test_X0[0:datalimit])
        test_Y = np.array(test_Y0[0:datalimit])
        print('train_X shape', train_X.shape)
        print('train_Y shape', train_Y.shape)
        X = np.array(train_X)

        def mizumashi(train_X, train_Y, rate):
            np.random.seed(42)
            augmented_X = [train_X]
            augmented_Y = [train_Y]
            for l in range(0, len(channels_label)):
                print('{0}: mean={1:.3f}, std={2:.3f}'.format(channels_label[l], np.nanmean(train_X[:, :, l]), np.nanstd(train_X[:, :, l])))
            for _ in range(rate - 1):
                noise = 0.01 * np.random.normal(loc=0.0, scale=1.0, size=train_X.shape)
                noise_ratio = 1 + noise
                augmented_X.append(train_X * noise_ratio)
                augmented_Y.append(train_Y)
            train_X_augmented = np.concatenate(augmented_X, axis=0)
            train_Y_augmented = np.concatenate(augmented_Y, axis=0)
            print('水増し後の train_X shape:', train_X_augmented.shape)
            print('水増し後の train_Y shape:', train_Y_augmented.shape)
            return (train_X_augmented, train_Y_augmented)
        if mizumashi_rate > 1:
            X, train_Y = mizumashi(X, train_Y, mizumashi_rate)
        model_output_path = model_path + modelname + '_' + region_name[0:4] + '.h5'
        model_output_path_keras2cpp = model_path + 'keras2cpp_' + modelname + '_' + region_name[0:4] + '.h5'
        checkpoint = ModelCheckpoint(model_output_path, monitor='val_loss', verbose=1, save_best_only=True, mode='min')
        print('\n\n*** Training Start ***')
        estimator = KerasRegressor(build_fn=reg_model_LSTM, epochs=epochs, batch_size=batch_size, verbose=1)
        history = estimator.fit(X, train_Y, validation_data=(test_X, test_Y), callbacks=[checkpoint])
        plotting_history(history, region_name[0:4])
        print('...done!')
        print('\n*** Prediction Acc with using Test data ***')
        f = open(output_path + '/train_parameters.txt', 'w')
        f.write('{0}\n'.format(label_name))
        f.write('epoch:{0}, batch_size:{1}, validation_split:{2}, datalimit:{3}, minimize_rate:{4}\n'.format(epochs, batch_size, validation_split, datalimit, minimize_rate))
        model = reg_model_LSTM()
        model.load_weights(model_output_path)
        from keras2cpp import export_model
        export_model(model, model_output_path_keras2cpp)
        f.close()

def test_plotting(img1, img2, title, clim, label1, label2):
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.figsize'] = [8, 8]
    plt.rcParams['figure.subplot.top'] = 0.92
    plt.rcParams['figure.subplot.bottom'] = 0.1
    plt.rcParams['figure.subplot.right'] = 0.96
    plt.rcParams['figure.subplot.left'] = 0.1
    west, east, south, north = (-180, 180, -90, 90)
    fig = plt.figure()
    ax1 = plt.subplot(211, projection=ccrs.PlateCarree())
    ax1.coastlines(resolution='10m')
    image = ax1.imshow(img1, aspect='equal', extent=(west, east, south, north), cmap='jet')
    plt.xlabel('Longitude [deg.]')
    plt.ylabel('Latitude [deg.]')
    ax1.set_aspect('equal')
    xticks = np.arange(west, east + 0.1, 30)
    yticks = np.arange(south, north + 0.1, 30)
    ax1.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax1.set_yticks(yticks, crs=ccrs.PlateCarree())
    lon_formatter = LongitudeFormatter(zero_direction_label=True, number_format='.0f', degree_symbol='')
    lat_formatter = LatitudeFormatter(number_format='.0f', degree_symbol='')
    ax1.xaxis.set_major_formatter(lon_formatter)
    ax1.yaxis.set_major_formatter(lat_formatter)
    image.set_clim(clim)
    plt.title(title)
    plt.colorbar(image, label=label1, shrink=0.7)
    ax1.set_aspect('equal')
    ax2 = plt.subplot(212, projection=ccrs.PlateCarree())
    ax2.coastlines(resolution='10m')
    image = ax2.imshow(img2, extent=(west, east, south, north), cmap='jet')
    plt.xlabel('Longitude [deg.]')
    plt.ylabel('Latitude [deg.]')
    ax2.set_aspect('equal')
    xticks = np.arange(west, east + 0.1, 30)
    yticks = np.arange(south, north + 0.1, 30)
    ax2.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax2.set_yticks(yticks, crs=ccrs.PlateCarree())
    ax2.xaxis.set_major_formatter(lon_formatter)
    ax2.yaxis.set_major_formatter(lat_formatter)
    image.set_clim(clim)
    plt.colorbar(image, label=label2, shrink=0.7)
    fname = 'prediction_' + title + '.png'
    plt.savefig(output_path + 'prediction/' + fname, dpi=256, facecolor='white')
    plt.close()

def variation_plot(x, y1, y2):
    plt.rcParams['font.size'] = 20
    plt.rcParams['figure.figsize'] = [24, 6]
    plt.rcParams['figure.subplot.bottom'] = 0.3
    plt.rcParams['figure.subplot.left'] = 0.08
    plt.rcParams['figure.subplot.right'] = 0.89
    plt.errorbar(x, y1, xerr=None, yerr=None, capsize=5, fmt='o', ls='-', c='red', markersize=10, markeredgecolor='black', label='Global BA (Prediction)')
    plt.errorbar(x, y2, xerr=None, yerr=None, capsize=5, fmt='o', ls='--', c='black', markersize=10, markeredgecolor='black', label='Global BA (GFED)')
    plt.legend()
    plt.xlabel('Date')
    plt.xticks(rotation=70)
    plt.ylabel('Burned Area [Mha]')
    fname = output_path + '/variation_pred_BA_notBIN_{0}-{1}.png'.format(str(x[0]), str(x[-1]))
    plt.savefig(fname)
    plt.close()
if test_mode == 1:
    model = reg_model_LSTM()
    tgt_xlen_train, tgt_ylen_train = (tgt_xlen, tgt_ylen)
    tgt_xlen, tgt_ylen = (tgt_xlen_test, tgt_ylen_test)
    print('Loading LULC')
    LULC_path = sorted(glob.glob('./anc/LC_GLC2000/LC_720_320.npy'))[0]
    LULC = np.load(LULC_path)
    LULC = dl.left_right_switch(LULC)
    ylen, xlen = LULC.shape
    print('x{0} y{1}'.format(xlen, ylen))
    unit = '[dimenhusionless]'
    print(LULC.dtype)
    LULC, LULC_fraction = dl.resize_with_one_hot(LULC, (tgt_ylen, tgt_xlen))
    BARE_ART_mask = np.where((LULC == 19) | (LULC == 21) | (LULC == 22), np.nan, 1)
    plt.imshow(BARE_ART_mask)
    plt.savefig('BARE_ART_mask')
    plt.close()
    biome_type_regions, biome_type_fraction, nan_area = get_biome_type_regions()
    result_img_list, pred_img_list = ([], [])
    f3 = open(output_path + 'prediction/txt/variation_list_{0}.txt'.format(str(dt.datetime.now()).replace(' ', '.')).replace('.', '_').replace(':', '-').replace('_txt', '.txt'), 'w')
    test_X_list_global, test_Y_list_global, dataset_YYYYMM_list, basis_regions, LAT = dataset_creator(test_YYYY_list, tgt_xlen, tgt_ylen)
    f2 = open(output_path + 'prediction/txt/acc_list.txt', 'w')
    f2.write('# title OA UA PA\n')
    f3.write('# YYYYMM region BA[Mha/month] BA_True[Mha/month] \n')
    global_sum_list = []
    global_sum_true_list = []
    YYYYMM_list_new = []
    for k in range(0, len(dataset_YYYYMM_list) - past_month_num + 1):
        YYYYMM = dataset_YYYYMM_list[k]
        i_start = -1
        i_end = 7
        num = 0
        pred_img_global = []
        for i in range(i_start, i_end):
            if i == -1:
                region_name = 'ocean'
                BA0_array = np.full((tgt_ylen, tgt_xlen), 0.0)
                pred_img_global.append(BA0_array)
                continue
            if i == 0:
                region_name = 'no biome'
                BA0_array = np.full((tgt_ylen, tgt_xlen), 0.0)
                pred_img_global.append(BA0_array)
                continue
            if i == 1:
                region_name = 'Boreal forest'
                KBDI_max, FDI_VPD_max, FWI_max = (300, 45, 20)
            if i == 2:
                region_name = 'Temperate forest'
                KBDI_max, FDI_VPD_max, FWI_max = (800, 60, 50)
            if i == 3:
                region_name = 'Tropical forest'
                KBDI_max, FDI_VPD_max, FWI_max = (800, 75, 50)
            if i == 4:
                region_name = 'Savanna'
                KBDI_max, FDI_VPD_max, FWI_max = (800, 30, 60)
            if i == 5:
                region_name = 'Peat'
                KBDI_max, FDI_VPD_max, FWI_max = (800, 75, 25)
            if i == 6:
                region_name = 'Agriculture'
                KBDI_max, FDI_VPD_max, FWI_max = (800, 45, 70)
            if i == 99:
                region_name = 'Global'
            print('\n* {0}/{1} : {2} *'.format(i, i_end - i_start - 1, region_name))
            test_X_list = test_X_list_global
            test_Y_list = test_Y_list_global
            print('Num of X_list', len(test_X_list), np.array(test_X_list).shape)
            test_X_list = np.array(test_X_list)
            if len(channels_label) >= 3:
                test_X_list[:, 0, :, :] = np.clip(test_X_list[:, 0, :, :], 0, KBDI_max)
                test_X_list[:, 1, :, :] = np.clip(test_X_list[:, 1, :, :], 0, FDI_VPD_max)
                test_X_list[:, 2, :, :] = np.clip(test_X_list[:, 2, :, :], 0, FWI_max)
            elif len(channels_label) == 1:
                if 'KBDI' in channels_label:
                    test_X_list[:, 0, :, :] = np.clip(test_X_list[:, 0, :, :], 0, KBDI_max)
                if 'FDI_VPD' in channels_label:
                    test_X_list[:, 0, :, :] = np.clip(test_X_list[:, 0, :, :], 0, FDI_VPD_max)
                if 'FWI' in channels_label:
                    test_X_list[:, 0, :, :] = np.clip(test_X_list[:, 0, :, :], 0, FWI_max)
            test_X_list_org = np.array(test_X_list)
            test_Y_list_org = np.array(test_Y_list)
            if normalize_switch == 1 and hist_switch != 1:
                test_X_list = self_normalize_list(test_X_list)
                test_Y_list = Y_normalize_list(test_Y_list)
            test_X_list = np.array(test_X_list)
            test_Y_list = np.array(test_Y_list)
            print('Num of X_list', len(test_X_list), test_X_list.shape)
            print('Num of Y_list', len(test_Y_list), test_Y_list.shape)
            if i == -1:
                for X, YYYYMM in zip(test_X_list, dataset_YYYYMM_list):
                    inputdata_display(X, YYYYMM + '_global')
            test_X_im, test_Y_im, tgt_YYYYMM = LSTM_reshaper_test(test_X_list, test_Y_list, past_month_num, dataset_YYYYMM_list, k)
            test_X_im_org, test_Y_im_org, tgt_YYYYMM = LSTM_reshaper_test(test_X_list_org, test_Y_list_org, past_month_num, dataset_YYYYMM_list, k)
            test_X_im = np.array(test_X_im)
            test_Y_im = np.array(test_Y_im)
            test_X_im_org = np.array(test_X_im_org)
            test_Y_im_org = np.array(test_Y_im_org)
            size_y, size_x = test_Y_im.shape
            print('test_X_im.shape', test_X_im.shape)
            model_output_path = model_path + modelname + '_' + region_name[0:4] + '.h5'
            model.load_weights(model_output_path)
            print('DEBUG TEST 1pixel')
            print(test_X_im[0, :, :])
            print(np.array(test_X_im[0, :, :]).shape)
            pred_img_linear = model.predict(test_X_im)
            pred_img = pred_img_linear.reshape(size_y, size_x)
            print('pred_img.shape', pred_img.shape)
            pred_img_global.append(pred_img)
            test_im_Y_global = test_Y_im
            num += 1
        print('biome_type_fraction :shape', biome_type_fraction.shape)
        print('pred_img_global :shape', np.array(pred_img_global).shape)
        pred_img_global_transposed = np.transpose(pred_img_global, (1, 2, 0))
        pred_img_global_weighted_sum = biome_type_fraction * pred_img_global_transposed
        pred_img_global_weighted_ave = np.nansum(pred_img_global_weighted_sum, axis=2) / np.nansum(biome_type_fraction, axis=2)
        print('pred_img_global_weighted_ave :shape', np.array(pred_img_global_weighted_ave).shape)
        pred_img_global = pred_img_global_weighted_ave * nan_area
        test_im_Y_global = test_im_Y_global * nan_area
        pred_img = rev_Y_normalize_list(pred_img_global)
        test_im_Y = rev_Y_normalize_list(test_im_Y_global)
        rev_cos = np.cos(LAT * np.pi / 180.0)
        pred_img = pred_img / np.where(rev_cos == 0, np.nan, rev_cos)
        pred_img = np.where(pred_img > 1, 1, pred_img)
        pred_img = np.where(pred_img < 0, 0, pred_img)
        test_im_Y = test_im_Y / np.where(rev_cos == 0, np.nan, rev_cos)
        pred_img = np.where(BARE_ART_mask != 1, 0, pred_img)
        YYYYMM = tgt_YYYYMM
        title = YYYYMM
        YYYYMM_list_new.append(YYYYMM)
        clim = [0.0, 0.1]
        test_im_Y = dl.left_right_switch(test_im_Y)
        pred_img = dl.left_right_switch(pred_img)
        if kona_switch != 1 and sensitivity_switch != 1:
            sc.diff_img(test_im_Y, pred_img, 'GFED BA fraction', 'Predicted BA fraction', [-clim[1], clim[1]], output_path + 'prediction/stat_calc/diff_img_' + YYYYMM + '.png')
            sc.diff_histogram(test_im_Y, pred_img, 'GFED BA fraction', 'Predicted BA fraction', output_path + 'prediction/stat_calc/diff_hist_' + YYYYMM + '.png')
            sc.scatter_plot_old(test_im_Y, pred_img, 'GFED BA fraction', 'Predicted BA fraction', clim, clim, output_path + 'prediction/stat_calc/scatter_' + YYYYMM + '.png')
            sc.histogram(test_im_Y, pred_img, 'GFED BA fraction', 'Predicted BA fraction', [1e-05, 1], output_path + 'prediction/stat_calc/hist_' + YYYYMM + '.png', 'log')
        t_end = time.time()
        print('{0:.3f} sec'.format(t_end - t_start))
        label1 = 'BA fraction (GFED true)'
        label2 = 'BA fraction (pred)'
        km_per_px = 40000 / pred_img.shape[1]
        area_km2 = km_per_px ** 2
        area_ha = area_km2 * 100
        area_Mha = area_ha / 1000000.0
        if kona_switch != 1:
            test_plotting(test_im_Y, pred_img, title, clim, label1, label2)
        print(pred_img.shape)
        print(test_im_Y.shape)
        print(np.nansum(pred_img))
        print(np.nansum(pred_img * np.abs(np.cos(LAT / 180 * np.pi))))
        global_sum = np.nansum(pred_img * np.abs(np.cos(LAT / 180 * np.pi))) * area_Mha
        global_sum_list.append(global_sum)
        global_sum_true = np.nansum(test_im_Y * np.abs(np.cos(LAT / 180 * np.pi))) * area_Mha
        global_sum_true_list.append(global_sum_true)
        f3.write('{0} {1} {2:.3f} {3:.3f}\n'.format(YYYYMM, 'global', global_sum, global_sum_true))
        if not os.path.exists(output_path + 'prediction/output/'):
            os.mkdir(output_path + 'prediction/output/')
        np_name = output_path + 'prediction/output/pred_BA_' + YYYYMM
        np.save(np_name, pred_img)
        print('saved... ', np_name)
    f2.close()
    f3.close()
    variation_plot(YYYYMM_list_new, global_sum_list, global_sum_true_list)
t_end = time.time()
print('{0:.3f} sec'.format(t_end - t_start))
print('...done!')
