import sys
base_dir = "/export/emc1/tanada/anc/KBDI/"
sys.path.append(base_dir)
sys.path.append(base_dir+"mymod")
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import datetime as dt
import netCDF4
import calendar
from mymod import data_loader as dl
import glob
import os
import cv2


current_date = dt.datetime.now()
YYYY_now, MM_now, DD_now = current_date.strftime('%Y'), current_date.strftime('%m'), current_date.strftime('%d')

if int(MM_now)==1:

    YYYY_now = str(int(YYYY_now)-1).zfill(4)
else:

    print()


YYYY_list = np.arange(int(YYYY_now),int(YYYY_now)+2,1)
MM_list = np.arange(1,13,1)
ROI_switch = 1
np_save_switch = 1
continue_switch = 1

output_size = 360,720
latlon = 0,360,-90,90
ROI_lat = 35,45
ROI_lon = -120,-110


output_bin_size_y = 360
output_bin_size_x = 720


images_dir = base_dir + "images/"
output_dir = base_dir + "output/"
output_dir_c = base_dir + "output_for_c++/"

if not os.path.exists(images_dir):
    os.mkdir(images_dir)
if not os.path.exists(output_dir):
    os.mkdir(output_dir)
if not os.path.exists(output_dir_c):
    os.mkdir(output_dir_c)


size_x,size_y = output_size[1],output_size[0]

def netCDF_loader(path, DD, tgt_dataset_name):
    dd = int(DD)-1

    nc_file = netCDF4.Dataset(path, 'r')


    data = np.array(nc_file[tgt_dataset_name][dd])

    x_len = data.shape[1]
    y_len = data.shape[2]
    data = data.reshape(x_len, y_len)
    data = np.flipud(data)
    data = np.where(data>1e10, np.nan, data)


    if tgt_dataset_name=="GPRCT":
        data = data*86400


    return data


def calculate_df(Tmax, KBDI_prev, R0):
    numerator = (203 - KBDI_prev) * (0.968 * np.exp(0.0875 * Tmax + 1.552) - 8.3) * 10**-3
    denominator = 1 + 10.88 * np.exp(-0.001736 * R0)
    DF = numerator / denominator
    DF = np.where(Tmax<6.78,0,DF)
    return DF


def calculate_rf(Rt, Rt_prev):
    RF = np.where((Rt>=5.1)&(Rt_prev<5.1),Rt-5.1,0)
    RF = np.where(Rt_prev>=5.1,Rt,RF)
    RF = np.where(Rt<5.1,0,RF)


    return RF


def calculate_kbdi(KBDI_prev, DF, RF):
    KBDI_current = KBDI_prev + DF - RF
    KBDI_current = np.where(KBDI_current<0,0,KBDI_current)
    return KBDI_current

def output_binary(tgt_data, size_x, size_y, fname):
    data_resized = cv2.resize(tgt_data, (size_x,size_y))
    data_resized = np.array(data_resized, dtype=np.float32)

    data_resized.tofile(fname)


TE_PRCT_climate_path_list = sorted(glob.glob(base_dir+"../TE_climate/PRCT_climate*.npy"))
TE_PRCT_climate_list = []
for TE_PRCT_climate_path in TE_PRCT_climate_path_list:
    TE_PRCT_climate_list.append(np.load(TE_PRCT_climate_path))
R0 = np.nansum(TE_PRCT_climate_list,axis=0)
plt.imshow(R0)
plt.colorbar(label="Precipitation [mm/year]")
plt.savefig(images_dir+"R0")
plt.close()

fname_R0 = output_dir_c + "R0_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
output_binary(R0,output_bin_size_x,output_bin_size_y,fname_R0)


if continue_switch==1:
    KBDI_prev = np.load(output_dir+"{0}12/KBDI_inch_{0}1231.npy".format(YYYY_list[0]-1)) /800 * 203

    PRCT_path_tmp = base_dir+"./anc/TE_ALL_DATA/JRA55/daily/{0}12/YEE2_JRA-55_GPRCT_D{0}12_GLB050.nc"
    PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY_list[0]-1)))
    if not len(PRCT_path_list)>0:
        print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY_list[0]-1)))

    PRCT_list = []
    for num, PRCT_path in enumerate(PRCT_path_list):
        PRCT_list.append(netCDF_loader(PRCT_path, "31", "GPRCT"))
    Rt_prev = np.nanmean(PRCT_list,axis=0)
else:
    KBDI_prev = np.zeros(output_size)
    Rt_prev = np.zeros(output_size)


YYYYMMDD_list=[]
YYYYMMDD_dt_list=[]
Tmax_ROI_mean_list=[]
PRCT_ROI_mean_list=[]
KBDI_ROI_mean_list=[]
num = 0
for YYYY in YYYY_list:
    for MM in MM_list:
        YYYY = str(YYYY)
        MM = str(MM).zfill(2)

        monthly_day_counts = calendar.monthrange(int(YYYY),int(MM))[1]

        for DD in range(1,monthly_day_counts+1):
            DD = str(DD).zfill(2)
            YYYYMMDD = YYYY+MM+DD
            if not os.path.exists(output_dir_c+YYYY+MM):
                os.mkdir(output_dir_c+YYYY+MM)

            print("*********")
            print(YYYY+MM+DD)
            print("*********")

            if int(YYYY)<=2023:
                Temp_path_tmp = base_dir+"../JRA55_netCDF/JRA55_HIGH_RES_Daily_anl_surf/{0}/anl_surf.{1}{2}.nc"
                Temp_path_list = sorted(glob.glob(Temp_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(Temp_path_list)>0:
                    print("Not found Temperature file:{0}".format(Temp_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))


                Tmax_list = []
                for num, Temp_path in enumerate(Temp_path_list):

                    temp = dl.JRA55_netCDF_loader(Temp_path,"2_metre_temperature")
                    temp = np.where(temp<1,np.nan,temp)
                    if num == 0:
                        Tmax = temp
                    else:
                        Tmax = np.fmax(temp, Tmax)

            elif int(YYYY)>=2024:
                Temp_path_tmp = base_dir+"../JRA3Q_grib2nc_converter/output/{0}/anl_surf_2_metre_temperature_minmax_{1}.nc"
                Temp_path_list = sorted(glob.glob(Temp_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(Temp_path_list)>0:
                    print("Not found Temperature file:{0}".format(Temp_path_tmp.format(YYYY+MM,YYYY+MM+DD)))

                Temp_path = Temp_path_list[0]
                Tmax = dl.JRA3Q_netCDF_loader(Temp_path,"2_metre_temperature_max")
                Tmax = np.where(Tmax<1,np.nan,Tmax)


            Tmax = Tmax - 273.15
            Tmax = cv2.resize(Tmax, (output_size[1], output_size[0]))


            fname_Tmax = output_dir_c + YYYY+MM + "/Tmax_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            output_binary(Tmax,output_bin_size_x,output_bin_size_y,fname_Tmax)


            if int(YYYY)<=2023:
                PRCT_path_tmp = base_dir+"./anc/TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GPRCT_D{0}_GLB050.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                PRCT_list = []
                for num, PRCT_path in enumerate(PRCT_path_list):
                    if YYYYMMDD == "20210119":
                        PRCT_list.append(netCDF_loader(PRCT_path, "18", "GPRCT"))
                    else:
                        PRCT_list.append(netCDF_loader(PRCT_path, DD, "GPRCT"))
                Rt = np.nanmean(PRCT_list,axis=0)

            elif int(YYYY)>=2024:
                PRCT_path_tmp = base_dir+"../JRA3Q_grib2nc_converter/output/{0}/fcst_phy2m_mean_total_precipitation_rate_{1}.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                PRCT_path = PRCT_path_list[0]
                Rt = dl.JRA3Q_netCDF_loader(PRCT_path, "mean_total_precipitation_rate")

            Rt = cv2.resize(Rt, (output_size[1], output_size[0]))

            fname_Rt = output_dir_c + YYYY+MM + "/PRCT_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            output_binary(Rt,output_bin_size_x,output_bin_size_y,fname_Rt)


            DF = calculate_df(Tmax, KBDI_prev, R0)
            RF = calculate_rf(Rt, Rt_prev)
            KBDI_current = calculate_kbdi(KBDI_prev, DF, RF)


            conversion_factor = 800 / 203
            KBDI_current_inch = KBDI_current * conversion_factor


            if not os.path.exists(output_dir+YYYY+MM):
                os.mkdir(output_dir+YYYY+MM)
            if np_save_switch == 1:
                np.save(output_dir+YYYY+MM+"/KBDI_inch_"+YYYYMMDD+".npy", KBDI_current_inch)


            KBDI_prev = KBDI_current
            Rt_prev = Rt

            if ROI_switch == 1:
                Tmax_ROI = dl.ROI_cut(Tmax, latlon, ROI_lat, ROI_lon)
                PRCT_ROI = dl.ROI_cut(Rt, latlon, ROI_lat, ROI_lon)
                KBDI_ROI = dl.ROI_cut(KBDI_current_inch, latlon, ROI_lat, ROI_lon)


                YYYYMMDD_list.append(YYYYMMDD)
                YYYYMMDD_dt_list.append(pd.to_datetime(YYYYMMDD, format='%Y%m%d'))
                Tmax_ROI_mean_list.append(np.nanmean(Tmax_ROI))
                PRCT_ROI_mean_list.append(np.nanmean(PRCT_ROI))
                KBDI_ROI_mean_list.append(np.nanmean(KBDI_ROI))

            num+=1


if ROI_switch ==1:


    fig, ax1 = plt.subplots()
    plt.rcParams["figure.figsize"] = [15, 8]
    plt.rcParams["figure.subplot.bottom"] = 0.30
    plt.rcParams["figure.subplot.right"] = 0.95
    plt.rcParams["figure.subplot.left"] = 0.15
    plt.rcParams["figure.subplot.top"] = 0.85
    plt.rcParams["font.size"] = 14

    color = 'tab:blue'
    ax1.set_xlabel('YYYYMMDD')
    ax1.set_ylabel('KBDI (hundredths of an inch)', color=color)
    ax1.set_ylim(0,800)
    ax1.plot(YYYYMMDD_dt_list, KBDI_ROI_mean_list, color=color, label='KBDI')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()

    color = 'tab:red'
    ax2.set_ylabel('Temperature (°C)', color=color)
    ax2.plot(YYYYMMDD_dt_list, Tmax_ROI_mean_list, color=color, linestyle='dashed', label='Temperature (°C)')
    ax2.tick_params(axis='y', labelcolor=color)

    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))

    color = 'tab:green'
    ax3.set_ylabel('Precipitation (mm)', color=color)
    ax3.plot(YYYYMMDD_dt_list, PRCT_ROI_mean_list, color=color, linestyle='dotted', label='Precipitation (mm)')
    ax3.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title('KBDI, Temperature, and Precipitation over Days')


    for label in ax1.get_xticklabels():
        label.set_rotation(80)

    fig.legend(loc='upper left', bbox_to_anchor=(0.1,0.9))
    plt.savefig("variation_{0}-{1}.png".format(YYYY_list[0], YYYY_list[-1]))
    plt.close()


with open(output_dir+'output_{0}-{1}.txt'.format(YYYY_list[0], YYYY_list[-1]),'w') as file:
    for YYYYMMDD,tmax,prct,kbdi in zip(YYYYMMDD_list,Tmax_ROI_mean_list,PRCT_ROI_mean_list,KBDI_ROI_mean_list):
        file.write(f"{YYYYMMDD} {tmax} {prct} {kbdi}\n")
