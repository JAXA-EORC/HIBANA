import numpy as np
import matplotlib.pyplot as plt

import cv2
import os
import glob
import h5py


from mymod import stat_calc as sc
from mymod import data_loader as dl


global_switch = 1
regional_switch = 1

GDP_correction_switch=1


BEexp_switch = 1
if BEexp_switch == 1:
    BEmax = 1.0
    A0 = 1.0


YYYY_list = np.arange(2003,2026)
YYYY_list = np.arange(2018,2020)
YYYY_list = np.arange(2003,2015)
YYYY_list = np.arange(2011,2023)
YYYY_list = np.arange(2011,2023)
MM_list = np.arange(1,13)
DD_list = np.arange(1,32)


tgt_EM_source = "C"
clim = 0.1,1000

tgt_ylen = 360
tgt_xlen = 720
latlon = -180,180,-90,90

ROI_switch = 0
ROI_lat = None
ROI_lon = None
if ROI_switch==1:

    ROI_lat = 30,40
    ROI_lon = -120,-110

    ROI_lat = 50,70
    ROI_lon = -120,-100


tgt_dir = "./images/KBDI_FDI_VPD_FWI_notBIN_LSTM9_GFED5_LAI_LCfrac0.8_size360-720_batch50_mizumashi1_NoAnomaly_limFWIs_2001-2010_150000/"

anomaly_show_switch = 0

if GDP_correction_switch==1:
    output_path = tgt_dir+"GDP_correction/emission/"
else:
    output_path = tgt_dir+"prediction/emission/"
dl.auto_mkdir(output_path)


AGB_path = "anc/AGB_SGLI/images/output/averaged_AGB.npy"

LC_path  = "anc/LC_GLC2000/LC_720_320.npy"
GFED_regions_path = "anc/GFED/GFED_regions_720_360.npy"


def GFED_loader(YYYY,MM,tgt_source):
    GFED_h5_path_list = glob.glob("anc/GFED/GFED5_Beta_monthly_"+ YYYY +".nc")


    if len(GFED_h5_path_list) >0:
        GFED_h5_path = GFED_h5_path_list[0]
        with h5py.File(GFED_h5_path, 'r') as f:
            if "GFED5" in GFED_h5_path:
                basis_regions = np.array(f["basisregions"])
                GFED = np.array(f[tgt_source][int(MM)-1])
                unit = f[tgt_source].attrs["units"]


        ylen,xlen = GFED.shape
        print(GFED_h5_path_list)
        print("x{0} y{1}".format(xlen,ylen))


        return GFED, basis_regions
    else:
        print("No GFED data... {0}".format("anc/GFED/*"+ YYYY +"*hdf5"))
        return None


def region_cut(data,basis_regions,i):
    region_area = np.where(basis_regions==i,1,np.nan)
    data_i = data*region_area
    return data_i


GFED_regions_name_list = "BONA","TENA","CEAM","NHSA","SHSA","EURO","MIDE","NHAF","SHAF","BOAS","CEAS","SEAS","EQAS","AUST"
def get_biome_type_regions():
    GFED_regions = np.load(GFED_regions_path)
    GFED_regions = dl.left_right_switch(GFED_regions)
    print("GFED_regions : x{0} y{1}".format(GFED_regions.shape[0],GFED_regions.shape[1]))
    LC = np.load(LC_path)
    LC = dl.left_right_switch(LC)

    print("LC : x{0} y{1}".format(LC.shape[0],LC.shape[1]))


    biome_type = np.where((LC>=11)&(LC<=15) & (GFED_regions>=1)&(GFED_regions<=14),4,-1)
    biome_type = np.where((LC>=16)&(LC<=18) & (GFED_regions>=1)&(GFED_regions<=14),6,biome_type)
    biome_type = np.where((LC>=19)&(LC<=23) & (GFED_regions>=1)&(GFED_regions<=14),0,biome_type)


    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==1),1,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==2),2,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==3),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==4),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==5),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==6),2,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==7),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==8),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==9),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==10),1,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==11),2,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==12),3,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==13),5,biome_type)

    biome_type = np.where((LC>=1)&(LC<=10) & (GFED_regions==14),2,biome_type)

    region_name_label = "0: No biome 1:Boreal forest 2:Temperate forest 3:Tropical forest 4:Savanna 5:Peat 6:Agriculture"


    biome_type, biome_type_fraction = dl.resize_with_one_hot(biome_type, (tgt_ylen,tgt_xlen))
    nan_area = np.where(biome_type>=0,1,np.nan)

    biome_type = np.where(biome_type==-1, np.nan, biome_type)
    return biome_type, biome_type_fraction, nan_area


def variation_plot(x,y1,y2,title,fname):
    plt.rcParams["font.size"] = 20
    plt.rcParams["figure.figsize"] = [26, 6]
    plt.rcParams["figure.subplot.bottom"] = 0.3
    plt.rcParams["figure.subplot.left"] = 0.06
    plt.rcParams["figure.subplot.right"] = 0.97

    plt.errorbar(x, y1, xerr=None, yerr=None, capsize=5, fmt="o", ls="-", c = "red", markersize=10, markeredgecolor="black",label="Global {0} Emission (Prediction)".format(tgt_EM_source))
    plt.errorbar(x, y2, xerr=None, yerr=None, capsize=5, fmt="o", ls="--", c = "black", markersize=10, markeredgecolor="black",label="Global {0} Emission (GFED)".format(tgt_EM_source))

    plt.legend()
    plt.title(title)
    plt.xlabel("Date")
    plt.xticks(rotation=70)
    plt.ylabel("Emission [Tg{0}/day]".format(tgt_EM_source))

    plt.savefig(fname)
    plt.close()


def get_EF(specie):


    emission_data = {
        "DM": [1000, 1000, 1000, 1000, 1000, 1000],
        "C": [488.273, 464.989, 489.416, 491.751, 570.055, 480.352],
        "CO2": [1686, 1489, 1647, 1643, 1703, 1585],
        "CO": [63, 127, 88, 93, 210, 102],
        "CH4": [1.94, 5.96, 3.36, 5.07, 20.8, 5.82],
        "NMHC": [3.4, 8.4, 8.4, 1.7, 1.7, 9.9],
        "H2": [1.7, 2.03, 2.03, 3.36, 3.36, 2.59],
        "NOx": [3.9, 0.9, 1.92, 2.55, 1, 3.11],
        "N2O": [0.2, 0.41, 0.16, 0.2, 0.2, 0.1],
        "PM2.5": [7.17, 15.3, 12.9, 9.1, 9.1, 6.26],
        "TPM": [8.5, 17.6, 17.6, 13, 13, 12.4],
        "TPC": [3, 10.1, 10.1, 5.24, 6.06, 3.05],
        "OC": [2.62, 9.6, 9.6, 4.71, 6.02, 2.3],
        "BC": [0.37, 0.5, 0.5, 0.52, 0.04, 0.75],
        "SO2": [0.48, 1.1, 1.1, 0.4, 0.4, 0.4],
        "C2H6": [0.66, 1.79, 0.63, 0.71, 0.71, 0.91],
        "CH3OH": [1.18, 2.82, 1.74, 2.43, 8.46, 3.29],
        "C2H5OH": [0.024, 0.055, 0.1, 0.037, 0.037, 0.035],
        "C3H8": [0.1, 0.44, 0.22, 0.126, 0.126, 0.28],
        "C2H2": [0.24, 0.18, 0.26, 0.44, 0.06, 0.27],
        "C2H4": [0.82, 1.42, 1.17, 1.06, 2.57, 1.46],
        "C3H6": [0.79, 1.13, 0.61, 0.64, 3.05, 0.68],
        "C5H8": [0.039, 0.15, 0.099, 0.13, 1.38, 0.38],
        "C10H16": [0.081, 2.003, 2.003, 0.15, 0.15, 0.005],
        "C7H8": [0.08, 0.48, 0.19, 0.26, 1.55, 0.19],
        "C6H6": [0.2, 1.11, 0.27, 0.39, 3.19, 0.15],
        "C8H10": [0.014, 0.18, 0.13, 0.11, 0.11, 0.114],
        "Toluene_lump": [0.270, 1.626, 0.540, 0.697, 4.360, 0.415],
        "Higher_Alkenes": [0.133, 0.385, 0.369, 0.267, 0.267, 0.333],
        "Higher_Alkanes": [0.055, 0.349, 0.225, 0.072, 0.072, 0.340],
        "CH2O": [0.73, 1.86, 2.09, 1.73, 1.4, 2.08],
        "C2H4O": [0.57, 0.77, 0.77, 1.55, 3.27, 1.24],
        "C3H6O": [0.16, 0.75, 0.54, 0.63, 1.25, 0.45],
        "NH3": [0.52, 2.72, 0.84, 1.33, 1.33, 2.17],
        "C2H6S": [0.0013, 0.00465, 0.008, 0.00135, 0.00135, 0.0013],
        "HCN": [0.41, 1.52, 0.72, 0.42, 8.11, 0.29],
        "HCOOH": [0.21, 0.57, 0.28, 0.79, 0.38, 1],
        "CH3COOH": [3.55, 4.41, 2.13, 3.05, 8.97, 5.59],
        "MEK": [0.181, 0.22, 0.13, 0.5, 0.5, 0.9],
        "CH3COCHO": [0.73, 0.73, 0.73, 0.73, 0.73, 0.73],
        "HOCH2CHO": [0.25, 0.86, 0.86, 0.74, 0.74, 0.71]
    }

    return emission_data.get(specie, None)


def get_EmissionFactor(biome_type, tgt_source):


    EF_SAVA, EF_BORE, EF_TEMP, EF_TROP, EF_PEAT, EF_AGRI = get_EF(tgt_source)
    print("EF_BORE, EF_TEMP, EF_TROP, EF_SAVA, EF_PEAT, EF_AGRI")
    print(EF_BORE, EF_TEMP, EF_TROP, EF_SAVA, EF_PEAT, EF_AGRI)
    EF = np.where(biome_type==1,EF_BORE,np.nan)
    EF = np.where(biome_type==2,EF_TEMP,EF)
    EF = np.where(biome_type==3,EF_TROP,EF)
    EF = np.where(biome_type==4,EF_SAVA,EF)
    EF = np.where(biome_type==5,EF_PEAT,EF)
    EF = np.where(biome_type==6,EF_AGRI,EF)

    return EF


def get_AGB(AGB_path):
    AGB = np.load(AGB_path)
    AGB = cv2.resize(np.where(AGB>0,AGB,0), (tgt_xlen,tgt_ylen))

    AGB = AGB*1000/0.01/1000/1000

    return AGB


def get_BE():
    LC = np.load(LC_path)

    print("LC : x{0} y{1}".format(LC.shape[0],LC.shape[1]))

    BE = np.where(LC==1,0.25,np.nan)
    BE = np.where(LC==2,0.25,BE)
    BE = np.where(LC==3,0.4,BE)
    BE = np.where(LC==4,0.25,BE)
    BE = np.where(LC==5,0.25,BE)
    BE = np.where(LC==6,0.25,BE)
    BE = np.where(LC==7,0.0,BE)
    BE = np.where(LC==8,0.0,BE)
    BE = np.where(LC==9,0.35,BE)
    BE = np.where(LC==10,0.0,BE)
    BE = np.where(LC==11,0.9,BE)
    BE = np.where(LC==12,0.4,BE)
    BE = np.where(LC==13,0.9,BE)
    BE = np.where(LC==14,0.6,BE)
    BE = np.where(LC==15,0.0,BE)
    BE = np.where(LC==16,0.6,BE)
    BE = np.where(LC==17,0.8,BE)
    BE = np.where(LC==18,0.75,BE)
    BE = np.where(LC==19,0.0,BE)
    BE = np.where(LC==20,0.0,BE)
    BE = np.where(LC==21,0.0,BE)
    BE = np.where(LC==22,0.0,BE)
    BE = np.where(LC==23,0.0,BE)

    return BE


def BEexp_model(AGB, BEmax, A0):
    if BEmax < 0 or A0 <= 0:
        raise ValueError("BEmax must be >= 0 and A0 must be > 0.")

    AGB_safe = np.maximum(np.nan_to_num(AGB, nan=0.0), 0.0)
    return BEmax * A0 * (-np.expm1(-AGB_safe / A0))


def calc_emission(BAfrac, remaining_AGB):


    valid = np.isfinite(BAfrac)
    BAfrac_safe = np.clip(
        np.nan_to_num(BAfrac, nan=0.0),
        0.0,
        1.0
    )

    if BEexp_switch == 1:

        burned_fuel = BAfrac_safe * BEexp_model(remaining_AGB, BEmax, A0)


        remaining_AGB = np.maximum(remaining_AGB - burned_fuel, 0.0)
    else:

        burned_fuel = BAfrac_safe * BE * remaining_AGB

        remaining_AGB = remaining_AGB * (1.0 - BAfrac_safe * BE)


    Emission = burned_fuel * EF


    Emission = np.where(valid, Emission, np.nan)

    return Emission, remaining_AGB


AGB = get_AGB(AGB_path)
biome_type_regions, biome_type_fraction, nan_area = get_biome_type_regions()
biome_type_regions = dl.left_right_switch(biome_type_regions)
EF = get_EmissionFactor(biome_type_regions, tgt_EM_source)
BE = get_BE()
EF = cv2.resize(EF, (tgt_xlen,tgt_ylen))
BE = cv2.resize(BE, (tgt_xlen,tgt_ylen))


no_plot_switch = 0

if global_switch == 1:
    global_sum_list = []
    global_sum_true_list = []
    global_sum_BA_list = []
    global_sum_true_BA_list = []
    YYYYMM_list = []


    pred_map_list = []
    GFED_map_list = []

    pred_BA_list_Y = []
    GFED_BA_list_Y = []
    pred_EM_list_Y = []
    GFED_EM_list_Y = []
    for YYYY in YYYY_list:
        YYYY = str(YYYY)
        i=0


        remaining_AGB = AGB.copy()

        pred_BA_list_M = []
        GFED_BA_list_M = []
        pred_EM_list_M = []
        GFED_EM_list_M = []
        for MM in MM_list:
            MM = str(MM).zfill(2)

            if int(YYYY)<2002 or int(YYYY)>2022:
                GFED_BA = np.full((tgt_ylen,tgt_xlen), np.nan)
            else:
                GFED_BA, basis_regions = GFED_loader(YYYY,MM,"burned_area")
            GFED_BA_org = cv2.resize(GFED_BA, (tgt_xlen,tgt_ylen))
            DD_count = 0
            YYYYMM = YYYY+MM


            if GDP_correction_switch==1:
                BAfrac_path = glob.glob(tgt_dir+"GDP_correction/output/pred_BA_{0}.npy".format(YYYYMM))
            else:
                BAfrac_path = glob.glob(tgt_dir+"prediction/output/pred_BA_{0}.npy".format(YYYYMM))
            print(BAfrac_path)
            if len(BAfrac_path)!=0:


                pred_BA = np.load(BAfrac_path[0])

                print("org ylen xlen", pred_BA.shape)
                pred_BA = cv2.resize(pred_BA,(tgt_xlen,tgt_ylen))
                print("tgt ylen xlen", tgt_ylen, tgt_xlen)
                land_area = np.where(pred_BA>=0,1,np.nan)


                if int(YYYY)<2002 or int(YYYY)>2022:
                    GFED_EM = np.full((tgt_ylen,tgt_xlen), np.nan)
                    no_plot_switch = 1
                else:

                    GFED_EM,_ = GFED_loader(YYYY,MM,tgt_EM_source)
                    GFED_EM = cv2.resize(GFED_EM, (tgt_xlen,tgt_ylen))


                if anomaly_show_switch == 1:

                    GFED_climate = np.load("anc/GFED_climate/climate_GFED5_{0}.npy".format(MM))
                    GFED_climate = cv2.resize(GFED_climate, (GFED.shape[1],GFED.shape[0]))
                    GFED_climate = dl.left_right_switch(GFED_climate)

                    pred_BA = pred_BA - GFED_climate
                    GFED = GFED - GFED_climate

                pred_EM, remaining_AGB = calc_emission(pred_BA, remaining_AGB)


                km_per_px = 40000/tgt_xlen
                area_km2 = km_per_px**2
                area_m2 = area_km2*1e6
                area_ha  = area_km2*100
                area_Mha = area_ha/1e6
                lat_list = np.linspace(90,-90,tgt_ylen)
                lon_list = np.linspace(-180,180,tgt_xlen)
                LON, LAT = np.meshgrid(lon_list,lat_list)
                g2Tg = 1e-12


                if ROI_switch==1:
                    pred_BA = dl.ROI_cut(pred_BA, latlon, ROI_lat, ROI_lon)
                    GFED_BA = dl.ROI_cut(GFED_BA_org, latlon, ROI_lat, ROI_lon)
                    pred_EM = dl.ROI_cut(pred_EM, latlon, ROI_lat, ROI_lon)
                    GFED_EM = dl.ROI_cut(GFED_EM, latlon, ROI_lat, ROI_lon)
                    LAT = dl.ROI_cut(LAT, latlon, ROI_lat, ROI_lon)

                else:
                    GFED_BA = GFED_BA_org


                GFED_regions = np.load(GFED_regions_path)
                GFED_EM = np.where(biome_type_regions>=0,GFED_EM,np.nan)

                pred_map_list.append(pred_EM)
                GFED_map_list.append(GFED_EM)

                fname = output_path+"pred_EM_map_{0}_{1}.png".format(tgt_EM_source,YYYYMM)
                dl.EQR_plotting(pred_EM, latlon, ROI_lat, ROI_lon, None, clim, "{0} pred_EM [Tg{0}/m$^2$/month]".format(tgt_EM_source), YYYYMM, "jet", fname)
                fname = output_path+"GFED_EM_map_{0}_{1}.png".format(tgt_EM_source,YYYYMM)
                dl.EQR_plotting(GFED_EM, latlon, ROI_lat, ROI_lon, None, clim, "{0} GFED EM [Tg{0}/m$^2$/month]".format(tgt_EM_source), YYYYMM, "jet", fname)


                global_sum_BA = np.nansum(pred_BA*np.abs(np.cos(LAT/180*np.pi))*area_Mha)
                global_sum_BA_list.append(global_sum_BA)
                global_sum_true_BA = np.nansum(GFED_BA*np.abs(np.cos(LAT/180*np.pi))*area_Mha)
                global_sum_true_BA_list.append(global_sum_true_BA)


                global_sum = np.nansum(pred_EM*np.abs(np.cos(LAT/180*np.pi)))*area_m2*g2Tg
                global_sum_list.append(global_sum)
                global_sum_true = np.nansum(GFED_EM*np.abs(np.cos(LAT/180*np.pi)))*area_m2*g2Tg
                global_sum_true_list.append(global_sum_true)

                pred_BA_list_M.append(pred_BA)
                GFED_BA_list_M.append(GFED_BA)
                pred_EM_list_M.append(pred_EM)
                GFED_EM_list_M.append(GFED_EM)


                print("{0:.3e}, {1:.3e}".format(global_sum, global_sum_true))

                YYYYMM_list.append(YYYY+MM)

                i+=1

        pred_BA_list_Y.append(np.nansum(pred_BA_list_M, axis=0))

        GFED_BA_list_Y.append(np.nansum(GFED_BA_list_M,axis=0))
        pred_EM_list_Y.append(np.nansum(pred_EM_list_M,axis=0))
        GFED_EM_list_Y.append(np.nansum(GFED_EM_list_M,axis=0))


    pred_BA_ave_Y = np.nanmean(pred_BA_list_Y,axis=0)
    GFED_BA_ave_Y = np.nanmean(GFED_BA_list_Y,axis=0)
    pred_EM_ave_Y = np.nanmean(pred_EM_list_Y,axis=0)
    GFED_EM_ave_Y = np.nanmean(GFED_EM_list_Y,axis=0)

    pred_EM_ave_Y *= land_area
    GFED_EM_ave_Y *= land_area


    fname = output_path+"70_pred_EM_map_mean_Y_{0}_{1}-{2}.png".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])

    dl.EQR_plotting(np.where(pred_EM_ave_Y<=0,np.nan,pred_EM_ave_Y), [-180,180,-90,90], None, None, 30, clim, "scale=log{0} Emission (Prediction) [g{0}/m$^2$/yr]".format(tgt_EM_source), "Predicted Yealy {0} Emission ({1}-{2} ave.)".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1]), "jet", fname)


    fname = output_path+"70_GFED_EM_map_mean_Y_{0}_{1}-{2}.png".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])

    dl.EQR_plotting(np.where(GFED_EM_ave_Y<=0,np.nan,GFED_EM_ave_Y), [-180,180,-90,90], None, None, 30, clim, "scale=log{0} Emission (GFED5) [g{0}/m$^2$/yr]".format(tgt_EM_source), "GFED5 Yealy {0} Emission ({1}-{2} ave.)".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1]), "jet", fname)


    fname = output_path+"70_pred_EM_map_mean_Y_{0}_{1}-{2}.npy".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])
    np.save(fname,np.where(pred_EM_ave_Y<=0,np.nan,pred_EM_ave_Y))

    fname = output_path+"70_GFED_EM_map_mean_Y_{0}_{1}-{2}.npy".format(tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])
    np.save(fname,np.where(GFED_EM_ave_Y<=0,np.nan,GFED_EM_ave_Y))


    if anomaly_show_switch==1:
        if not os.path.exists(output_path+"anomaly"):
            os.mkdir(output_path+"anomaly")
        fname_var = output_path+"anomaly/"+"/70_variation_pred_BA_{0}.png".format("global")
        fname_sca = output_path+"anomaly/"+"/70_scatter_variation_{0}.png".format("global")
        clim = [np.nanmin(np.array([np.nanmin(global_sum_list),np.nanmin(global_sum_true_list)])),np.nanmax(np.array([np.nanmax(global_sum_list),np.nanmax(global_sum_true_list)]))]
    else:
        fname_var= output_path+"/70_variation_pred_BA_{0}_{1}_{2}-{3}.png".format("global",tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])
        fname_sca = output_path+"/70_scatter_variation_{0}_{1}_{2}-{3}.png".format("global",tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1])
        clim = [0,np.nanmax(np.array([np.nanmax(global_sum_list),np.nanmax(global_sum_true_list)]))]

        if ROI_switch==1:
            fname_var= output_path+"/70_variation_pred_BA_{0}_{1}_{2}-{3}_lat={4}_{5}_lon={6}_{7}.png".format("global",tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1],ROI_lat[0],ROI_lat[1],ROI_lon[0],ROI_lon[1])
            fname_sca = output_path+"/70_scatter_variation_{0}_{1}_{2}-{3}_lat={4}_{5}_lon={6}_{7}.png".format("global",tgt_EM_source,YYYYMM_list[0],YYYYMM_list[-1],ROI_lat[0],ROI_lat[1],ROI_lon[0],ROI_lon[1])

    variation_plot(YYYYMM_list,global_sum_list, global_sum_true_list,"global",fname_var)

    sc.scatter_plot(GFED_EM_ave_Y,pred_EM_ave_Y,"GFED Emission [g{0} m$^{{-2}}$ yr$^{{-1}}$]".format(tgt_EM_source),"Predicted Emission [g{0} m$^{{-2}}$ yr$^{{-1}}$]".format(tgt_EM_source),clim,clim,fname_sca)


    variation_plot(YYYYMM_list,global_sum_BA_list, global_sum_true_BA_list,"global",fname_var.replace("_"+tgt_EM_source, "_"+"BA"))
    sc.scatter_plot(global_sum_true_BA_list,global_sum_BA_list,"GFED BA [Mha/month]".format(tgt_EM_source),"Predicted BA [Mha/month]".format(tgt_EM_source),clim,clim,fname_sca.replace("_"+tgt_EM_source, "_"+"BA"))


    f1 = open(fname_var.replace(".png",".txt"), "w")
    f1.write("# YYYYMM BA[Mha/day] GFED_BA[Mha/month] EM[Tg{0}/day] EM_GFED[Tg{0}/day]\n".format(tgt_EM_source))
    for i in range(0, len(YYYYMM_list)):
        YYYYMM = YYYYMM_list[i]
        BA = global_sum_BA_list[i]
        GFED_BA = global_sum_true_BA_list[i]
        EM = global_sum_list[i]
        EM_GFED = global_sum_true_list[i]
        str1 = "{0} {1:.3e} {2:.3e} {3:.3e} {4:.3e}\n".format(YYYYMM, BA, GFED_BA, EM, EM_GFED)
        f1.write(str1)
    f1.close()


if regional_switch == 1:


    GFED_region_pred_BA_list = []
    GFED_region_true_BA_list = []
    GFED_region_pred_list = []
    GFED_region_true_list = []


    for i in range(1,15):
        YYYYMMDD_list = []
        global_sum_list = []
        global_sum_true_list = []
        global_sum_BA_list = []
        global_sum_true_BA_list = []

        YYYYMM_list = []
        global_sum_BA_month_list = []
        global_sum_true_BA_month_list = []
        global_sum_month_list = []
        global_sum_true_month_list = []

        GFED_region_pred_BA_list_yyyy = []
        GFED_region_true_BA_list_yyyy = []
        GFED_region_pred_list_yyyy = []
        GFED_region_true_list_yyyy = []
        for YYYY in YYYY_list:
            YYYY = str(YYYY)
            num=0


            remaining_AGB = AGB.copy()

            pred_BA_list_M = []
            GFED_BA_list_M = []
            pred_EM_list_M = []
            GFED_EM_list_M = []

            GFED_region_pred_BA_list_yyyymm = []
            GFED_region_true_BA_list_yyyymm = []
            GFED_region_pred_list_yyyymm = []
            GFED_region_true_list_yyyymm = []
            for MM in MM_list:
                MM = str(MM).zfill(2)

                if int(YYYY)<2002 or int(YYYY)>2022:
                    GFED_BA = np.full((tgt_ylen,tgt_xlen), np.nan)
                else:
                    GFED_BA, basis_regions = GFED_loader(YYYY,MM,"burned_area")
                GFED_BA = cv2.resize(GFED_BA, (tgt_xlen,tgt_ylen))
                DD_count = 0
                YYYYMM = YYYY+MM


                if GDP_correction_switch == 1:
                    BAfrac_path = glob.glob(
                        tgt_dir + "GDP_correction/output/pred_BA_{0}.npy".format(YYYYMM)
                    )
                else:
                    BAfrac_path = glob.glob(
                        tgt_dir + "prediction/output/pred_BA_{0}.npy".format(YYYYMM)
                    )
                print(BAfrac_path)


                if len(BAfrac_path)!=0:


                    pred_BA = np.load(BAfrac_path[0])

                    print("org ylen xlen", pred_BA.shape)
                    pred_BA = cv2.resize(pred_BA,(tgt_xlen,tgt_ylen))
                    print("tgt ylen xlen", tgt_ylen, tgt_xlen)
                    land_area = np.where(pred_BA>=0,1,np.nan)


                    if int(YYYY)<2002 or int(YYYY)>2022:
                        GFED_EM = np.full((tgt_ylen,tgt_xlen), np.nan)
                        no_plot_switch = 1
                    else:

                        GFED_EM,_ = GFED_loader(YYYY,MM,tgt_EM_source)
                        GFED_EM = cv2.resize(GFED_EM, (tgt_xlen,tgt_ylen))

                    if i==0:
                        region_name = "no biome"
                        continue

                    print(pred_BA.shape)
                    print(np.array(biome_type_regions).shape)


                    GFED_regions = np.load(GFED_regions_path)

                    pred_BA_i = region_cut(pred_BA, GFED_regions, i)
                    GFED_BA_i = region_cut(GFED_BA, GFED_regions, i)

                    if anomaly_show_switch == 1:
                        GFED_climate = np.load("anc/GFED_climate/climate_{0}.npy".format(MM))
                        GFED_climate = cv2.resize(GFED_climate, (GFED_i.shape[1],GFED_i.shape[0]))
                        GFED_climate = dl.left_right_switch(GFED_climate)

                        pred_BA_i = pred_BA_i - GFED_climate
                        GFED_i = GFED_i - GFED_climate

                    pred_EM_i, remaining_AGB = calc_emission(pred_BA_i, remaining_AGB)


                    GFED_EM = np.where(biome_type_regions>=0,GFED_EM,np.nan)
                    GFED_EM_i = region_cut(GFED_EM, GFED_regions, i)


                    km_per_px = 40000/tgt_xlen
                    area_km2 = km_per_px**2
                    area_m2 = area_km2*1e6
                    area_ha  = area_km2*100
                    area_Mha = area_ha/1e6
                    lat_list = np.linspace(90,-90,tgt_ylen)
                    lon_list = np.linspace(-180,180,tgt_xlen)
                    LON, LAT = np.meshgrid(lon_list,lat_list)
                    g2Tg = 1e-12


                    global_sum_BA = np.nansum(pred_BA_i*np.abs(np.cos(LAT/180*np.pi)))*area_Mha
                    global_sum_BA_list.append(global_sum_BA)
                    global_sum_true_BA = np.nansum(GFED_BA_i*np.abs(np.cos(LAT/180*np.pi)))*area_Mha
                    global_sum_true_BA_list.append(global_sum_true_BA)


                    global_sum = np.nansum(pred_EM_i*np.abs(np.cos(LAT/180*np.pi)))*area_m2*g2Tg
                    global_sum_list.append(global_sum)
                    global_sum_true = np.nansum(GFED_EM_i*np.abs(np.cos(LAT/180*np.pi)))*area_m2*g2Tg
                    global_sum_true_list.append(global_sum_true)

                    print("{0:.3e}, {1:.3e}".format(global_sum, global_sum_true))

                    YYYYMM_list.append(YYYY+MM)


                    GFED_region_pred_BA_list_yyyymm.append(global_sum_BA)
                    GFED_region_true_BA_list_yyyymm.append(global_sum_true_BA)
                    GFED_region_pred_list_yyyymm.append(global_sum)
                    GFED_region_true_list_yyyymm.append(global_sum_true)

                    num+=1

            GFED_region_pred_BA_list_yyyy.append(np.nansum(GFED_region_pred_BA_list_yyyymm))
            GFED_region_true_BA_list_yyyy.append(np.nansum(GFED_region_true_BA_list_yyyymm))
            GFED_region_pred_list_yyyy.append(np.nansum(GFED_region_pred_list_yyyymm))
            GFED_region_true_list_yyyy.append(np.nansum(GFED_region_true_list_yyyymm))


        GFED_region_pred_BA_list.append(np.nanmean(GFED_region_pred_BA_list_yyyy))
        GFED_region_true_BA_list.append(np.nanmean(GFED_region_true_BA_list_yyyy))
        GFED_region_pred_list.append(np.nanmean(GFED_region_pred_list_yyyy))
        GFED_region_true_list.append(np.nanmean(GFED_region_true_list_yyyy))

        print(GFED_region_pred_list)
        print(GFED_region_true_list)

    f = open(output_path+"Emission_val_GFED_regions.txt", "w")
    f.write(f"# region, pred_BA[Mha/yr], GFED_EM[Mha/yr], pred_EM[Tg {tgt_EM_source}/yr], GFED_EM[Tg {tgt_EM_source}/yr]\n")
    for i in range(0,len(GFED_regions_name_list)):
        string = "{0} {1:.3f} {2:.3f} {3:.3f} {4:.3f}\n".format(GFED_regions_name_list[i],GFED_region_pred_BA_list[i],GFED_region_true_BA_list[i],GFED_region_pred_list[i],GFED_region_true_list[i])
        print(string)
        f.write(string)
    f.close()


    a


    NONP_pred_list = np.array(BORE_pred_list)+np.array(TROP_pred_list)+np.array(SAVA_pred_list)
    NONP_true_list = np.array(BORE_true_list)+np.array(TROP_true_list)+np.array(SAVA_true_list)
    PEAT_pred_list = np.array(PEAT_pred_list)
    PEAT_true_list = np.array(PEAT_true_list)
    DEFO_pred_list = np.array(TROP_pred_list)
    DEFO_true_list = np.array(TROP_true_list)
    AGRI_pred_list = np.array(AGRI_pred_list)
    AGRI_true_list = np.array(AGRI_true_list)


    label_list = "SAVA","TROP","BORE","TEMP","AGRI","PEAT"

    if anomaly_show_switch==1:
        fname_pred = output_path+"anomaly/BAR_variation_pred_BA_{0}.png".format("global")
        fname_true = output_path+"anomaly/BAR_variation_true_BA_{0}.png".format("global")
    else:
        fname_pred = output_path+"/BAR_variation_pred_BA_{0}.png".format("global")
        fname_true = output_path+"/BAR_variation_true_BA_{0}.png".format("global")


    plt.rcParams["font.size"] = 21
    plt.rcParams["figure.figsize"] = [12, 6]
    plt.rcParams["figure.subplot.bottom"] = 0.1
    plt.rcParams["figure.subplot.right"] = 0.9
    plt.rcParams["figure.subplot.left"] = 0.1
    SAVA_pred_all = np.nansum(TROP_pred_list)
    BORE_pred_all = np.nansum(BORE_pred_list)
    TEMP_pred_all = np.nansum(TEMP_pred_list)
    PEAT_pred_all = np.nansum(PEAT_pred_list)
    TROP_pred_all = np.nansum(TROP_pred_list)
    AGRI_pred_all = np.nansum(AGRI_pred_list)

    pred_all = np.nansum([SAVA_pred_all,TROP_pred_all,BORE_pred_all,TEMP_pred_all,AGRI_pred_all,PEAT_pred_all])

    ratio_list = np.array([SAVA_pred_all,TROP_pred_all,BORE_pred_all,TEMP_pred_all,AGRI_pred_all,PEAT_pred_all])/pred_all
    flag_pie_list = label_list

    pie_colors = ["0.3", "0.4", "0.6", "0.7", "0.8", "0.9"]

    fig, ax = plt.subplots()
    wedges, texts = ax.pie(
        ratio_list,
        colors=pie_colors,
        startangle=90,
        counterclock=False,
        labeldistance=1.05
    )


    for i, p in enumerate(wedges):
        ang = (p.theta2 - p.theta1)/2. + p.theta1
        x = np.cos(np.deg2rad(ang))
        y = np.sin(np.deg2rad(ang))
        horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
        connectionstyle = "angle,angleA=0,angleB={}".format(ang)
        ax.annotate(f"{flag_pie_list[i]} ({ratio_list[i]*100:.1f}%)",
                    xy=(x, y), xytext=(1.35*np.sign(x), 1.4*y),
                    horizontalalignment=horizontalalignment,
                    arrowprops=dict(arrowstyle="-", connectionstyle=connectionstyle))


    plt.savefig(output_path+"/PIE_pred.png")
    plt.close()


    SAVA_true_all = np.nansum(TROP_true_list)
    BORE_true_all = np.nansum(BORE_true_list)
    TEMP_true_all = np.nansum(TEMP_true_list)
    PEAT_true_all = np.nansum(PEAT_true_list)
    TROP_true_all = np.nansum(TROP_true_list)
    AGRI_true_all = np.nansum(AGRI_true_list)
    true_all = np.nansum([SAVA_true_all,TROP_true_all,BORE_true_all,TEMP_true_all,AGRI_true_all,PEAT_true_all])

    ratio_list = np.array([SAVA_true_all,TROP_true_all,BORE_true_all,TEMP_true_all,AGRI_true_all,PEAT_true_all])/true_all
    flag_pie_list = label_list

    fig, ax = plt.subplots()
    wedges, texts = ax.pie(
        ratio_list,
        colors=pie_colors,
        startangle=90,
        counterclock=False,
        labeldistance=1.0
    )


    for i, p in enumerate(wedges):
        ang = (p.theta2 - p.theta1)/2. + p.theta1
        x = np.cos(np.deg2rad(ang))
        y = np.sin(np.deg2rad(ang))
        horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
        connectionstyle = "angle,angleA=0,angleB={}".format(ang)
        ax.annotate(f"{flag_pie_list[i]} ({ratio_list[i]*100:.1f}%)",
                    xy=(x, y), xytext=(1.35*np.sign(x), 1.4*y),
                    horizontalalignment=horizontalalignment,
                    arrowprops=dict(arrowstyle="-", connectionstyle=connectionstyle))


    plt.savefig(output_path+"/PIE_true.png")
    plt.close()


aaaa

