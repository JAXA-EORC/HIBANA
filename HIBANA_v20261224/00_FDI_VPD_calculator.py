import sys
base_dir = "/export/emc1/tanada/anc/FDI_VPD/"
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


YYYY_list = np.arange(int(YYYY_now),int(YYYY_now)+1,1)
MM_list = np.arange(int(MM_now),int(MM_now)+1,1)
MM_list = np.arange(2,13,1)

ROI_switch = 1
np_save_switch = 1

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


tgt_ylen,tgt_xlen = output_size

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
    if tgt_dataset_name=="GDT":
        data = data - 273.15


    return data

def netCDF_loader_MODIS_LAI(path, tgt_dataset_name):

    nc_file = netCDF4.Dataset(path, 'r')


    data = np.array(nc_file[tgt_dataset_name])


    if tgt_dataset_name=="LAI":
        data = data
    if tgt_dataset_name=="GPRCT":
        data = data*86400
    if tgt_dataset_name=="GDT":
        data = data - 273.15


    return data


def calculate_Z(T_C):
    T_K = T_C + 273.15
    Z = -7.90298 * (373.15 / T_K - 1) + 5.02808 * np.log10(373.15 / T_K) - 1.3816e-7 * (10**(11.344 * (1 - T_K / 373.15)) - 1) + 8.1328e-3 * (10**(-3.49149 * (373.15 / T_K - 1)) - 1) + np.log10(1013.246)
    return Z


def calc_Flammability(RH, T_C, VD, R):
    c_R = 2
    Z = calculate_Z(T_C)
    F = 10**Z * (1 - RH / 100) * VD * np.exp(-c_R * R)
    return F

YYYYMMDD_list=[]
YYYYMMDD_dt_list=[]
T_C_ROI_mean_list=[]
RH_ROI_mean_list=[]
VD_ROI_mean_list=[]
R_ROI_mean_list=[]
FDI_VPD_ROI_mean_list=[]

num = 0
for YYYY in YYYY_list:
    for MM in MM_list:
        YYYY = str(YYYY)
        MM = str(MM).zfill(2)
        if not os.path.exists(output_dir_c+YYYY+MM):
            os.mkdir(output_dir_c+YYYY+MM)

        monthly_day_counts = calendar.monthrange(int(YYYY),int(MM))[1]

        for DD in range(1,monthly_day_counts+1):
            DD = str(DD).zfill(2)
            YYYYMMDD = YYYY+MM+DD
            print("*********")
            print(YYYY+MM+DD)
            print("*********")

            delta_deg = 30
            clim = None


            def convert_to_DDD(YYYY,MMDD):
                print(YYYY,MMDD)

                date = dt.datetime.strptime(YYYY+MMDD, '%Y%m%d')

                DDD = date.timetuple().tm_yday
                return int(DDD)

            def find_previous_8day_DDD(DDD, start=1, end=365):

                DDD_8_list = list(range(start, end + 1, 8))

                previous_DDD_8 = max([day for day in DDD_8_list if day <= DDD], default=None)
                return f"{previous_DDD_8:03d}" if previous_DDD_8 is not None else None

            def convert_to_MMDD_from_DDD(YYYY,DDD):
                YYYYMMDD_dt = dt.datetime(int(YYYY),1,1)+dt.timedelta(days=int(DDD)-1)
                MMDD = YYYYMMDD_dt.strftime("%m%d")
                return MMDD


            DDD = convert_to_DDD(YYYY,MM+DD)

            previous_DDD_8 = find_previous_8day_DDD(DDD)
            previous_MMDD_8 = convert_to_MMDD_from_DDD(YYYY, previous_DDD_8)
            if int(YYYY+MM)<=201803:
                print(DDD, previous_DDD_8)
                LAI_path = glob.glob("/export/emc1/tanada/public/MODIS/GlobMap_LAI_V3/*HDF/GlobMapLAIV3.A{0}{1}.Global.hdf".format(YYYY,previous_DDD_8))[0]
                print(LAI_path)
                LAI = netCDF_loader_MODIS_LAI(LAI_path, "LAI")
                LAI = dl.left_right_switch(LAI)
                xlen = LAI.shape[1]
                ylen = LAI.shape[0]
                reso = 360 / xlen
                points_to_add = int((90-63) / reso)
                add_array = np.full((points_to_add, xlen), 0)
                LAI = np.vstack([LAI, add_array])


                LAI = cv2.resize(LAI, (tgt_xlen,tgt_ylen))
            elif int(YYYY+MM)>=201804 and int(YYYY+MM)<=202012:

                DDD = convert_to_DDD(YYYY,MM+DD)
                previous_DDD_8 = find_previous_8day_DDD(DDD)
                print(DDD, previous_DDD_8)
                LAI_path = glob.glob("/export/emc1/tanada/public/MODIS/GlobMap_LAI_V3/*HDF/GlobMapLAIV3.A{0}{1}.Global.hdf".format(YYYY,previous_DDD_8))[0]
                print(LAI_path)
                LAI = netCDF_loader_MODIS_LAI(LAI_path, "LAI")
                LAI = dl.left_right_switch(LAI)
                xlen = LAI.shape[1]
                ylen = LAI.shape[0]
                reso = 360 / xlen
                points_to_add = int((90-63) / reso)
                add_array = np.full((points_to_add, xlen), 0)
                LAI = np.vstack([LAI, add_array])


                LAI = cv2.resize(LAI, (tgt_xlen,tgt_ylen))


                LAI_path = glob.glob("/export/bass/archive/mos/GCOM-C/savedata/gcc1/real/sgli/product/L3SG/3/LAI__8D/{0}{1}/GC1SG1_{0}{2}D08D_D0000_3MSG_LAI_F_*.h5".format(YYYY,previous_MMDD_8[0:2],previous_MMDD_8))[-1]
                print(LAI_path)
                LAI_SGLI = dl.SGLI_simple_loader(LAI_path, "LAI_AVE")
                LAI_SGLI = dl.left_right_switch(LAI_SGLI)
                LAI_SGLI = cv2.resize(LAI_SGLI, (tgt_xlen,tgt_ylen))

                LAI_SGLI_clim_path = glob.glob("/export/emc1/tanada/public/MODIS/climatology/GlobMap_LAI_V3_clim/SGLI_L3_LAI_8D_YYYY{0}.npy".format(previous_DDD_8))[0]
                LAI_SGLI_clim = np.load(LAI_SGLI_clim_path)
                LAI_SGLI_clim = dl.left_right_switch(LAI_SGLI_clim)
                LAI_SGLI_clim = cv2.resize(LAI_SGLI_clim, (tgt_xlen,tgt_ylen))
                LAI_MODIS_clim_path = glob.glob("/export/emc1/tanada/public/MODIS/climatology/GlobMap_LAI_V3_clim/GlobMapLAIV3.AYYYY{0}.Global.npy".format(previous_DDD_8))[0]
                LAI_MODIS_clim = np.load(LAI_MODIS_clim_path)
                LAI_MODIS_clim = dl.left_right_switch(LAI_MODIS_clim)
                LAI_MODIS_clim = cv2.resize(LAI_MODIS_clim, (tgt_xlen,tgt_ylen))

                LAI_clim_bias = LAI_SGLI_clim - LAI_MODIS_clim
                LAI_SGLI = LAI_SGLI - LAI_clim_bias
                LAI = np.where(LAI_SGLI>=0,LAI_SGLI,LAI)
            elif int(YYYY+MM)>=202101:


                LAI_path = glob.glob("/export/bass/archive/mos/GCOM-C/savedata/gcc1/real/sgli/product/L3SG/3/LAI__8D/{0}{1}/GC1SG1_{0}{2}D08D_D0000_3MSG_LAI_F_*.h5".format(YYYY,previous_MMDD_8[0:2],previous_MMDD_8))[-1]
                print(LAI_path)
                LAI_SGLI = dl.SGLI_simple_loader(LAI_path, "LAI_AVE")
                LAI_SGLI = dl.left_right_switch(LAI_SGLI)
                LAI_SGLI = cv2.resize(LAI_SGLI, (tgt_xlen,tgt_ylen))

                LAI_SGLI_clim_path = glob.glob("/export/emc1/tanada/public/MODIS/climatology/GlobMap_LAI_V3_clim/SGLI_L3_LAI_8D_YYYY{0}.npy".format(previous_DDD_8))[0]
                LAI_SGLI_clim = np.load(LAI_SGLI_clim_path)
                LAI_SGLI_clim = dl.left_right_switch(LAI_SGLI_clim)
                LAI_SGLI_clim = cv2.resize(LAI_SGLI_clim, (tgt_xlen,tgt_ylen))
                LAI_MODIS_clim_path = glob.glob("/export/emc1/tanada/public/MODIS/climatology/GlobMap_LAI_V3_clim/GlobMapLAIV3.AYYYY{0}.Global.npy".format(previous_DDD_8))[0]
                LAI_MODIS_clim = np.load(LAI_MODIS_clim_path)
                LAI_MODIS_clim = dl.left_right_switch(LAI_MODIS_clim)
                LAI_MODIS_clim = cv2.resize(LAI_MODIS_clim, (tgt_xlen,tgt_ylen))

                LAI_clim_bias = LAI_SGLI_clim - LAI_MODIS_clim
                LAI_SGLI = LAI_SGLI - LAI_clim_bias
                LAI = np.where(LAI_SGLI>=0,LAI_SGLI,LAI_SGLI_clim)
                LAI = np.where(LAI_SGLI>=0,LAI_SGLI,LAI_MODIS_clim)


            fname_LAI = output_dir_c + YYYY+MM + "/LAI_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(LAI,output_bin_size_x,output_bin_size_y,fname_LAI)


            if int(YYYY)<=2023:
                GDT_path_tmp = base_dir +"./anc/TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GDT_D{0}_GLB050.nc"
                GDT_path_list = sorted(glob.glob(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(GDT_path_list)>0:
                    print("Not found Temperature file:{0}".format(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                GDT_list = []
                for num, GDT_path in enumerate(GDT_path_list):
                    if YYYYMMDD == "20210119":
                        GDT_list.append(netCDF_loader(GDT_path, "18", "GDT"))
                    else:
                        GDT_list.append(netCDF_loader(GDT_path, DD, "GDT"))
                T = np.nanmean(GDT_list,axis=0)
            elif int(YYYY)>=2024:
                GDT_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_2_metre_temperature_{1}.nc"
                GDT_path_list = sorted(glob.glob(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(GDT_path_list)>0:
                    print("Not found Temperature file:{0}".format(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                GDT_path = GDT_path_list[0]
                T = dl.JRA3Q_netCDF_loader(GDT_path,"2_metre_temperature")
                T = T-273.15
            T = cv2.resize(T, (tgt_xlen,tgt_ylen))


            fname_Tmean = output_dir_c + YYYY+MM + "/Tmean_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(T,output_bin_size_x,output_bin_size_y,fname_Tmean)


            if int(YYYY)<=2023:
                PRCT_path_tmp = base_dir +"./anc/TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GPRCT_D{0}_GLB050.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                PRCT_list = []
                for num, PRCT_path in enumerate(PRCT_path_list):
                    if YYYYMMDD == "20210119":
                        PRCT_list.append(netCDF_loader(PRCT_path, "18", "GPRCT"))
                    else:
                        PRCT_list.append(netCDF_loader(PRCT_path, DD, "GPRCT"))
                P = np.nanmean(PRCT_list,axis=0)
            elif int(YYYY)>=2024:
                PRCT_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/fcst_phy2m_mean_total_precipitation_rate_{1}.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                PRCT_path = PRCT_path_list[0]
                P = dl.JRA3Q_netCDF_loader(PRCT_path,"mean_total_precipitation_rate")
            P = cv2.resize(P, (tgt_xlen,tgt_ylen))


            if int(YYYY)<=2023:
                RH_path_tmp = base_dir +"./anc/JRA55_netCDF/JRA55_HIGH_RES_Daily_anl_surf/{0}/anl_surf.{1}{2}.nc"
                RH_path_list = sorted(glob.glob(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(RH_path_list)>0:
                    print("Not found Precipitation file:{0}".format(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                RH_list = []
                for num, RH_path in enumerate(RH_path_list):
                    RH_list.append(dl.JRA55_netCDF_loader(RH_path,"2_metre_relative_humidity"))
                RH = np.nanmean(RH_list,axis=0)
            elif int(YYYY)>=2024:
                RH_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_2_metre_relative_humidity_{1}.nc"
                RH_path_list = sorted(glob.glob(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(RH_path_list)>0:
                    print("Not found Precipitation file:{0}".format(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                RH_path = RH_path_list[0]
                RH = dl.JRA3Q_netCDF_loader(RH_path,"2_metre_relative_humidity")
            RH = cv2.resize(RH, (tgt_xlen,tgt_ylen))


            fname_RH = output_dir_c + YYYY+MM + "/RH_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(RH,output_bin_size_x,output_bin_size_y,fname_RH)


            F = calc_Flammability(RH, T, LAI, P)


            FDI_VPD = F


            delta_deg = 30
            clim = 0,1


            if not os.path.exists(output_dir+YYYY+MM):
                os.mkdir(output_dir+YYYY+MM)
            if np_save_switch == 1:
                np.save(output_dir+YYYY+MM+"/FDI_VPD_"+YYYYMMDD+".npy", FDI_VPD)


            if ROI_switch == 1:
                T_C_ROI = dl.ROI_cut(T, latlon, ROI_lat, ROI_lon)
                RH_ROI = dl.ROI_cut(RH, latlon, ROI_lat, ROI_lon)
                VD_ROI = dl.ROI_cut(LAI, latlon, ROI_lat, ROI_lon)
                R_ROI = dl.ROI_cut(P, latlon, ROI_lat, ROI_lon)
                FDI_VPD_ROI = dl.ROI_cut(FDI_VPD, latlon, ROI_lat, ROI_lon)


                YYYYMMDD_list.append(YYYYMMDD)
                YYYYMMDD_dt_list.append(pd.to_datetime(YYYYMMDD, format='%Y%m%d'))
                T_C_ROI_mean_list.append(np.nanmean(T_C_ROI))
                RH_ROI_mean_list.append(np.nanmean(RH_ROI))
                VD_ROI_mean_list.append(np.nanmean(VD_ROI))
                R_ROI_mean_list.append(np.nanmean(R_ROI))
                FDI_VPD_ROI_mean_list.append(np.nanmean(FDI_VPD_ROI))

            num+=1


if ROI_switch ==1:


    fig, ax1 = plt.subplots()
    plt.rcParams["figure.figsize"] = [15, 8]
    plt.rcParams["figure.subplot.bottom"] = 0.30
    plt.rcParams["figure.subplot.right"] = 0.95
    plt.rcParams["figure.subplot.left"] = 0.15
    plt.rcParams["figure.subplot.top"] = 0.85
    plt.rcParams["font.size"] = 14


    color = 'tab:red'
    ax1.set_xlabel('YYYYMMDD')
    ax1.set_ylabel('Temperature (°C)', color=color)
    ax1.plot(YYYYMMDD_dt_list, T_C_ROI_mean_list, color=color, label='Temperature (°C)')
    ax1.tick_params(axis='y', labelcolor=color)


    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Relative Humidity (%)', color=color)
    ax2.plot(YYYYMMDD_dt_list, RH_ROI_mean_list, color=color, linestyle='dashed', label='Relative Humidity (%)')
    ax2.tick_params(axis='y', labelcolor=color)


    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    color = 'tab:green'
    ax3.set_ylabel('Vapor Pressure Deficit (hPa)', color=color)
    ax3.plot(YYYYMMDD_dt_list, VD_ROI_mean_list, color=color, linestyle='dotted', label='Vapor Pressure Deficit (hPa)')
    ax3.tick_params(axis='y', labelcolor=color)


    ax4 = ax1.twinx()
    ax4.spines['right'].set_position(('outward', 120))
    color = 'tab:purple'
    ax4.set_ylabel('Rainfall (mm)', color=color)
    ax4.plot(YYYYMMDD_dt_list, R_ROI_mean_list, color=color, linestyle='dashdot', label='Rainfall (mm)')
    ax4.tick_params(axis='y', labelcolor=color)


    ax5 = ax1.twinx()
    ax5.spines['right'].set_position(('outward', 180))
    color = 'tab:orange'
    ax5.set_ylabel('FDI VPD', color=color)
    ax5.plot(YYYYMMDD_dt_list, FDI_VPD_ROI_mean_list, color=color, linestyle='solid', label='FDI VPD')
    ax5.tick_params(axis='y', labelcolor=color)


    fig.tight_layout()
    plt.title('Temperature, Humidity, Vapor Pressure Deficit, Rainfall, and FDI VPD over Days')


    for label in ax1.get_xticklabels():
        label.set_rotation(80)


    fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))


    plt.savefig("variation_{0}-{1}.png".format(YYYY_list[0],YYYY_list[-1]))
    plt.close()


output_file = output_dir + 'output_{0}-{1}.txt'.format(YYYY_list[0], YYYY_list[-1])
with open(output_file, 'w') as file:

    file.write("YYYYMMDD T_C RH VD R FDI_VPD\n")


    for YYYYMMDD, t_c, rh, vd, r, fdi_vpd in zip(
        YYYYMMDD_list,
        T_C_ROI_mean_list,
        RH_ROI_mean_list,
        VD_ROI_mean_list,
        R_ROI_mean_list,
        FDI_VPD_ROI_mean_list
    ):
        file.write(f"{YYYYMMDD} {t_c:.2f} {rh:.2f} {vd:.2f} {r:.2f} {fdi_vpd:.2e}\n")
