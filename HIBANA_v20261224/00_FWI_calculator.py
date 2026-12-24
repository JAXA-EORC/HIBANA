import sys
base_dir = "/export/emc1/tanada/anc/FireWeatherIndex/"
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
ROI_lat = 35,45
ROI_lon = -120,-110

latlon = 0,360,-90,90
delta_deg = 30
clim = None


output_bin_size_y = 360
output_bin_size_x = 720


images_dir = base_dir + "images/"
output_dir = base_dir + "output/"
output_dir_c = base_dir + "output_for_c++/"


if not os.path.exists(images_dir):
    os.mkdir(images_dir)
if not os.path.exists(images_dir+"FWI"):
    os.mkdir(images_dir+"FWI")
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
    if tgt_dataset_name=="GDT":
        data = data - 273.15


    return data


def calc_day_length_factor(latitude, month):
    mid_month_days = [15, 45, 75, 105, 135, 165, 195, 225, 255, 285, 315, 345]
    if month < 1 or month > 12:
        raise ValueError("Month must be between 1 and 12.")
    DOY = mid_month_days[month - 1]

    latitude = -latitude
    declination = 23.44 * np.cos(np.radians((360 / 365) * (DOY - 81)))

    with np.errstate(invalid='ignore'):
        hour_angle = np.degrees(np.arccos(-np.tan(np.radians(latitude)) * np.tan(np.radians(declination))))

    sunrise = 12 - hour_angle / 15
    sunset = 12 + hour_angle / 15
    daylight_hours = sunset - sunrise

    daylight_hours = np.where(np.isnan(daylight_hours),
                              np.where((latitude > 0) & (declination > 0) | (latitude < 0) & (declination < 0), 24, 0),
                              daylight_hours)

    return daylight_hours


def calculate_ffmc(temp, rh, rain, wind, prev_ffmc):


    prev_m = 147.2 * (101 - prev_ffmc) / (59.5 + prev_ffmc)


    rf = rain - 0.5
    rf = np.where(rf>0, rf, 0)


    rf_safe = np.where(rf>0, rf, 1.0)
    delta_m = 42.5 * rf * np.exp(-100 / (251 - prev_m)) * (1 - np.exp(-6.93 / rf_safe))


    delta_m = np.where(prev_m>150, delta_m+0.0015*((prev_m-150)**2)*(rf**0.5), delta_m)
    m = prev_m + delta_m


    m = np.where(rf>0, np.minimum(m, 250), m)


    Ed = 0.942*rh**0.679 + 11*np.exp((rh-100)/10) + 0.18*(21.1-temp)*(1-np.exp(-0.115*rh))
    Ew = 0.618*rh**0.753 + 10*np.exp((rh-100)/10) + 0.18*(21.1-temp)*(1-np.exp(-0.115*rh))


    E = np.where(m>Ed, Ed, np.where(m<Ew, Ew, m))


    ko = 0.424*(1-(rh/100)**1.7) + 0.0694*np.sqrt(wind)*(1-(rh/100)**8)
    kd = ko * 0.581 * np.exp(0.0365 * temp)
    m_dry = np.where(m > Ed, Ed + (m-Ed)*10**(-kd), m)


    ko = 0.424*(1-((100-rh)/100)**1.7) + 0.0694*np.sqrt(wind)*(1-((100-rh)/100)**8)
    kw = ko * 0.581 * np.exp(0.0365 * temp)


    m_wet = np.where(m < Ew, Ew - (Ew-m)*10**(-kw), m)
    m = np.where(m>Ed, m_dry, np.where(m<Ew, m_wet, m))


    m = np.clip(m, 0, 250)


    ffmc = 59.5 * (250 - m) / (147.2 + m)


    ffmc = np.clip(ffmc, 0, 101)

    return ffmc, m, E

def calculate_dmc(temp, rh, rain, m, E, latitude, month, prev_dmc):


    month = int(month)

    rain_e = np.where(rain > 1.5, 0.92 * rain - 1.27, 0)

    b = np.where(prev_dmc <= 33, 100 / (0.5 + 0.3 * prev_dmc), 14 - 1.3 * np.log(prev_dmc))
    b = np.where(prev_dmc > 65, 6.2 * np.log(prev_dmc) - 17.2, b)

    m = m + 1000 * rain_e / (48.77 + b * rain_e)
    m = np.clip(m, 0, 300)

    dmc_rain = 244.72 - 43.43 * np.log(m-E)


    Le = calc_day_length_factor(latitude, month)

    K = 1.894 * (temp + 1.1) * (100 - rh) * Le * 1e-6

    dmc_dry = prev_dmc + 100*K

    dmc = np.where(m-E>0, dmc_rain + 100*K , dmc_dry)
    dmc = np.clip(dmc, 0, None)


    return dmc

def calculate_dc(temp, rain, latitude, month, prev_dc):
    month = int(month)


    prev_Q = 800 * np.exp(-prev_dc/400)


    rd = np.where(rain > 2.8, 0.83*rain - 1.27, 0)
    Q = prev_Q + 3.937*rd

    dc = 400 * np.log(800/Q)


    Le = calc_day_length_factor(latitude, month)
    Lf = Le*15/24 - 5


    V = 0.36*(temp+2.8) + Lf
    dc = dc + 0.5*V

    dc = np.clip(dc,0,800)


    return dc

def calculate_isi(wind, m):


    fw = np.exp(0.05039*wind)


    ff = (91.9*np.exp(-0.1386*m))*(1+ ((m)**5.31) / (4.93*1e7))


    isi = 0.208 * fw * ff


    return isi

def calculate_bui(dmc, dc):


    bui = np.where(dmc<0.4*dc, 0.8*dmc*dc / (dmc+0.4*dc), dmc)
    bui = np.where(dmc==0,0,bui)
    bui = np.where(bui>2*dmc,2*dmc,bui)


    return bui

def calculate_fwi(isi, bui):


    fd = np.where(bui <= 80, 0.626 * bui**0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))


    fwi_B = 0.1 * isi * fd
    fwi_B = np.where(fwi_B < 1, 1, fwi_B)


    fwi_S = np.exp(2.72 * (0.434 * np.log(fwi_B))**0.647)
    fwi_S = np.where(fwi_S<0.5, 0 , fwi_S)
    fwi_S = np.where(fwi_S>-999, fwi_S, 0)


    fwi_I = np.exp(np.log(fwi_S)**(1/0.647)/1.013)/0.289


    return fwi_S

def calculate_fwi_class(fwi_S):


    fwi_class = np.where(fwi_S>=2, 2, 1)
    fwi_class = np.where(fwi_S>=5, 3, fwi_class)
    fwi_class = np.where(fwi_S>=9, 4, fwi_class)
    fwi_class = np.where(fwi_S>=17, 5, fwi_class)
    fwi_class = np.where(fwi_S>=30, 6, fwi_class)
    return fwi_class

def calculate_dsr(fwi):


    dsr = 0.0272*fwi**1.77
    return dsr


if continue_switch==1:
    ffmc_init = np.load(output_dir+"{0}01/FFMC_{0}0101.npy".format(YYYY_list[0]))
    dmc_init = np.load(output_dir+"{0}01/DMC_{0}0101.npy".format(YYYY_list[0]))
    dc_init = np.load(output_dir+"{0}01/DC_{0}0101.npy".format(YYYY_list[0]))
else:
    ffmc_init = 85
    dmc_init = 6
    dc_init = 25


lat_list = np.linspace(90,-90,output_size[0])
lon_list = np.linspace(-180,180,output_size[1])
LON, LAT = np.meshgrid(lon_list,lat_list)
LON = dl.left_right_switch(LON)
LAT = dl.left_right_switch(LAT)
latitude = LAT

plt.imshow(latitude)
plt.colorbar()
plt.savefig(images_dir+"LAT")
plt.close()


YYYYMMDD_list=[]
YYYYMMDD_dt_list=[]
T_C_ROI_mean_list=[]
R_ROI_mean_list=[]
RH_ROI_mean_list=[]
W_ROI_mean_list=[]
FWI_ROI_mean_list=[]
num = 0
for YYYY in YYYY_list:
    for MM in MM_list:
        YYYY = str(YYYY)
        MM = str(MM).zfill(2)
        if not os.path.exists(output_dir_c+YYYY+MM):
            os.mkdir(output_dir_c+YYYY+MM)

        monthly_day_counts = calendar.monthrange(int(YYYY),int(MM))[1]

        for DD in range(1,monthly_day_counts+1):
            if continue_switch==1:
                if num==0:
                    num+=1
                    continue
            DD = str(DD).zfill(2)
            YYYYMMDD = YYYY+MM+DD
            print("*********")
            print(YYYY+MM+DD)
            print("*********")


            if int(YYYY)<=2023:
                GDT_path_tmp = base_dir +"../TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GDT_D{0}_GLB050.nc"
                GDT_path_list = sorted(glob.glob(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(GDT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                GDT_list = []
                for num, GDT_path in enumerate(GDT_path_list):
                    if YYYYMMDD == "20210119":
                        GDT_list.append(netCDF_loader(GDT_path, "18", "GDT"))
                    else:
                        GDT_list.append(netCDF_loader(GDT_path, DD, "GDT"))
                temps_2D = np.nanmean(GDT_list,axis=0)
            elif int(YYYY)>=2024:
                GDT_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_2_metre_temperature_{1}.nc"
                GDT_path_list = sorted(glob.glob(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(GDT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(GDT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                GDT_path = GDT_path_list[0]
                temps_2D = dl.JRA3Q_netCDF_loader(GDT_path,"2_metre_temperature")
                temps_2D = temps_2D-273.15
            temps_2D = cv2.resize(temps_2D, (output_size[1],output_size[0]))


            fname_t2 = output_dir_c + YYYY+MM + "/Tmean_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(temps_2D,output_bin_size_x,output_bin_size_y,fname_t2)


            if int(YYYY)<=2023:
                PRCT_path_tmp = base_dir +"../TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GPRCT_D{0}_GLB050.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                PRCT_list = []
                for num, PRCT_path in enumerate(PRCT_path_list):
                    if YYYYMMDD == "20210119":
                        PRCT_list.append(netCDF_loader(PRCT_path, "18", "GPRCT"))
                    else:
                        PRCT_list.append(netCDF_loader(PRCT_path, DD, "GPRCT"))
                rains_2D = np.nanmean(PRCT_list,axis=0)
            elif int(YYYY)>=2024:
                PRCT_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/fcst_phy2m_mean_total_precipitation_rate_{1}.nc"
                PRCT_path_list = sorted(glob.glob(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(PRCT_path_list)>0:
                    print("Not found Precipitation file:{0}".format(PRCT_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                PRCT_path = PRCT_path_list[0]
                rains_2D = dl.JRA3Q_netCDF_loader(PRCT_path,"mean_total_precipitation_rate")
            rains_2D = cv2.resize(rains_2D, (output_size[1],output_size[0]))


            if int(YYYY)<=2023:
                RH_path_tmp = base_dir +"../JRA55_netCDF/JRA55_HIGH_RES_Daily_anl_surf/{0}/anl_surf.{1}{2}.nc"
                RH_path_list = sorted(glob.glob(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(RH_path_list)>0:
                    print("Not found Precipitation file:{0}".format(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                RH_list = []
                for num, RH_path in enumerate(RH_path_list):
                    RH_list.append(dl.JRA55_netCDF_loader(RH_path,"2_metre_relative_humidity"))
                rhs_2D = np.nanmean(RH_list,axis=0)
            elif int(YYYY)>=2024:
                RH_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_2_metre_relative_humidity_{1}.nc"
                RH_path_list = sorted(glob.glob(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(RH_path_list)>0:
                    print("Not found Precipitation file:{0}".format(RH_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                RH_path = RH_path_list[0]
                rhs_2D = dl.JRA3Q_netCDF_loader(RH_path,"2_metre_relative_humidity")
            rhs_2D = cv2.resize(rhs_2D, (output_size[1],output_size[0]))


            fname_rh = output_dir_c + YYYY+MM + "/RH_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(rhs_2D,output_bin_size_x,output_bin_size_y,fname_rh)


            if int(YYYY)<=2023:
                GDU_path_tmp = base_dir +"../TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GDU_D{0}_GLB050.nc"
                GDU_path_list = sorted(glob.glob(GDU_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(GDU_path_list)>0:
                    print("Not found Precipitation file:{0}".format(GDU_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                GDU_list = []
                for num, GDU_path in enumerate(GDU_path_list):
                    if YYYYMMDD == "20210119":
                        GDU_list.append(netCDF_loader(GDU_path, "18", "GDU"))
                    else:
                        GDU_list.append(netCDF_loader(GDU_path, DD, "GDU"))
                GDU = np.nanmean(GDU_list,axis=0)

                GDV_path_tmp = base_dir +"../TE_ALL_DATA/JRA55/daily/{0}/YEE2_JRA-55_GDV_D{0}_GLB050.nc"
                GDV_path_list = sorted(glob.glob(GDV_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))
                if not len(GDV_path_list)>0:
                    print("Not found Precipitation file:{0}".format(GDV_path_tmp.format(YYYY+MM,YYYY+MM+DD,"*")))

                GDV_list = []
                for num, GDV_path in enumerate(GDV_path_list):
                    if YYYYMMDD == "20210119":
                        GDV_list.append(netCDF_loader(GDV_path, "18", "GDV"))
                    else:
                        GDV_list.append(netCDF_loader(GDV_path, DD, "GDV"))
                GDV = np.nanmean(GDV_list,axis=0)
            elif int(YYYY)>=2024:
                GDU_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_10_metre_u_wind_component_{1}.nc"
                GDU_path_list = sorted(glob.glob(GDU_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(GDU_path_list)>0:
                    print("Not found GDU file:{0}".format(GDU_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                GDU_path = GDU_path_list[0]
                GDU = dl.JRA3Q_netCDF_loader(GDU_path,"10_metre_u_wind_component")

                GDV_path_tmp = base_dir +"./anc/JRA3Q_grib2nc_converter/output/{0}/anl_surf_10_metre_v_wind_component_{1}.nc"
                GDV_path_list = sorted(glob.glob(GDV_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                if not len(GDV_path_list)>0:
                    print("Not found GDV file:{0}".format(GDV_path_tmp.format(YYYY+MM,YYYY+MM+DD)))
                GDV_path = GDV_path_list[0]
                GDV = dl.JRA3Q_netCDF_loader(GDV_path,"10_metre_v_wind_component")

            winds_2D = np.sqrt(GDU**2 + GDV**2)
            winds_2D = cv2.resize(winds_2D, (output_size[1],output_size[0]))


            fname_W = output_dir_c + YYYY+MM + "/W_"+YYYYMMDD+"_{0}-{1}.bin".format(output_bin_size_y,output_bin_size_x)
            dl.output_binary(winds_2D,output_bin_size_x,output_bin_size_y,fname_W)


            winds_2D = winds_2D*3.6

            ffmc, m, E = calculate_ffmc(temps_2D, rhs_2D, rains_2D, winds_2D, ffmc_init)
            dmc = calculate_dmc(temps_2D, rhs_2D, rains_2D, m, E, latitude, MM, dmc_init)
            dc = calculate_dc(temps_2D, rains_2D, latitude, MM, dc_init)


            isi = calculate_isi(winds_2D, m)
            bui = calculate_bui(dmc, dc)


            fwi = calculate_fwi(isi, bui)
            fwi_class = calculate_fwi_class(fwi)

            dsr = calculate_dsr(fwi)


            ffmc_init = ffmc
            dmc_init = dmc
            dc_init = dc


            if not os.path.exists(output_dir+YYYY+MM):
                os.mkdir(output_dir+YYYY+MM)
            if np_save_switch == 1:
                np.save(output_dir+YYYY+MM+"/FWI_"+YYYYMMDD+".npy", fwi)

                if MM+DD=="0101":
                    np.save(output_dir+YYYY+MM+"/FFMC_"+YYYYMMDD+".npy", ffmc)
                    np.save(output_dir+YYYY+MM+"/DMC_"+YYYYMMDD+".npy", dmc)
                    np.save(output_dir+YYYY+MM+"/DC_"+YYYYMMDD+".npy", dc)


            if ROI_switch == 1:
                T_C_ROI = dl.ROI_cut(temps_2D, latlon, ROI_lat, ROI_lon)
                R_ROI = dl.ROI_cut(rains_2D, latlon, ROI_lat, ROI_lon)
                RH_ROI = dl.ROI_cut(rhs_2D, latlon, ROI_lat, ROI_lon)
                W_ROI = dl.ROI_cut(winds_2D, latlon, ROI_lat, ROI_lon)
                FWI_ROI = dl.ROI_cut(fwi, latlon, ROI_lat, ROI_lon)


                YYYYMMDD_list.append(YYYYMMDD)
                YYYYMMDD_dt_list.append(pd.to_datetime(YYYYMMDD, format='%Y%m%d'))
                T_C_ROI_mean_list.append(np.nanmean(T_C_ROI))
                R_ROI_mean_list.append(np.nanmean(R_ROI))
                RH_ROI_mean_list.append(np.nanmean(RH_ROI))
                W_ROI_mean_list.append(np.nanmean(W_ROI))
                FWI_ROI_mean_list.append(np.nanmean(FWI_ROI))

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
    ax1.set_ylim(0, 50)
    ax1.plot(YYYYMMDD_dt_list, T_C_ROI_mean_list, color=color, label='Temperature (°C)')
    ax1.tick_params(axis='y', labelcolor=color)


    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Relative Humidity (%)', color=color)
    ax2.set_ylim(0, 100)
    ax2.plot(YYYYMMDD_dt_list, RH_ROI_mean_list, color=color, linestyle='dashed', label='Relative Humidity (%)')
    ax2.tick_params(axis='y', labelcolor=color)


    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    color = 'tab:green'
    ax3.set_ylabel('Rainfall (mm)', color=color)
    ax3.set_ylim(0, 300)
    ax3.plot(YYYYMMDD_dt_list, R_ROI_mean_list, color=color, linestyle='dotted', label='Rainfall (mm)')
    ax3.tick_params(axis='y', labelcolor=color)


    ax4 = ax1.twinx()
    ax4.spines['right'].set_position(('outward', 120))
    color = 'tab:purple'
    ax4.set_ylabel('Wind Speed (m/s)', color=color)
    ax4.set_ylim(0, 30)
    ax4.plot(YYYYMMDD_dt_list, W_ROI_mean_list, color=color, linestyle='dashdot', label='Wind Speed (m/s)')
    ax4.tick_params(axis='y', labelcolor=color)


    ax5 = ax1.twinx()
    ax5.spines['right'].set_position(('outward', 180))
    color = 'tab:orange'
    ax5.set_ylabel('FWI', color=color)
    ax5.set_ylim(0, 100)
    ax5.plot(YYYYMMDD_dt_list, FWI_ROI_mean_list, color=color, linestyle='solid', label='FWI')
    ax5.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title('Environmental Variables over Days')


    for label in ax1.get_xticklabels():
        label.set_rotation(80)

    fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
    plt.savefig("variation_{0}-{1}.png".format(YYYY_list[0],YYYY_list[-1]))
    plt.close()


output_file = output_dir + 'output_{0}-{1}.txt'.format(YYYY_list[0], YYYY_list[-1])
with open(output_file, 'w') as file:
    file.write("YYYYMMDD Temperature(°C) Rainfall(mm) RelativeHumidity(%) WindSpeed(m/s) FWI\n")
    for YYYYMMDD, t_c, r, rh, w, fwi in zip(
        YYYYMMDD_list, T_C_ROI_mean_list, R_ROI_mean_list, RH_ROI_mean_list, W_ROI_mean_list, FWI_ROI_mean_list
    ):
        file.write(f"{YYYYMMDD} {t_c} {r} {rh} {w} {fwi}\n")
