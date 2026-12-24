import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
import os
import glob
import pandas as pd

from mymod import data_loader as dl


GDP_th_TROP = 2.27e4
GDP_th_SAVA = 1.63e4
GDP_th_AGRI = 7.36e3


tgt_YYYY_list = np.arange(2002,2023,1)
tgt_YYYY_list = np.arange(2011,2023,1)


tgt_MM_list = np.arange(1,13,1)


train_YYYY_list = "2001","2002","2003","2004","2005","2006","2007","2008","2009","2010"
BASE_YYYY_list = train_YYYY_list


adjust_switch = 0

GDP_limit = 1e8


channels_label = "KBDI","FDI_VPD","FWI"
unit_list      = "[dimensionless]","[dimensionless]","[dimensionless]"


past_month_num = 9

tgt_xlen,tgt_ylen=720,360


out_xlen, out_ylen=720,360


epochs = 30
batch_size = 50

validation_split = 0.1
mizumashi_rate = 1

fraction_th = 0.8

datalimit = 150000

limited_FWIs_switch = 1
region_cut_switch = 1
balance_sampling_switch = 0
sample_times = 5
log_switch = 0
PINNs_switch = 0


if limited_FWIs_switch == 1:
    limited_FWIs_switch_str="_limFWIs"
else:
    limited_FWIs_switch_str=""

if region_cut_switch == 0:
    region_cut_switch_str="_global"
else:
    region_cut_switch_str=""

if balance_sampling_switch == 1:
    balance_sampling_switch_str="_sampling"+str(sample_times)
else:
    balance_sampling_switch_str=""

if log_switch == 1:
    log_switch_str="_logscale"
else:
    log_switch_str=""

if PINNs_switch == 1:
    PINNs_switch_str="_PINNs"
else:
    PINNs_switch_str=""


label_name = str(channels_label)[1:-1].replace("', '","_").replace("'","").replace(",","")+"_notBIN_LSTM{0}_GFED5_LAI_LCfrac{1}_size{2}-{3}_batch{4}_mizumashi{5}_NoAnomaly{6}{7}{8}{9}{10}_{11}-{12}_{13}".format(past_month_num, fraction_th, tgt_ylen, tgt_xlen, batch_size, mizumashi_rate, limited_FWIs_switch_str,region_cut_switch_str, balance_sampling_switch_str, log_switch_str, PINNs_switch_str, train_YYYY_list[0],train_YYYY_list[-1], datalimit)


modelname = 'regres_weights_'+ label_name

output_path = "images/"+label_name+"/GDP_correction/"
input_path = "images/"+label_name+"/prediction/output/"

if not os.path.exists(output_path):
    os.mkdir(output_path)


if adjust_switch ==1:
    adjust_str = "limit={0:.1e}".format(GDP_limit)
else:
    adjust_str = ""


def get_biome_type_regions():
    GFED_regions = np.load(GFED_regions_path)

    print("GFED_regions : x{0} y{1}".format(GFED_regions.shape[0],GFED_regions.shape[1]))
    LC = np.load(LC_path)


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

    if not os.path.exists("tmp_data/biome_type/"):
        os.mkdir("tmp_data/biome_type/")
    print("biome_type_fraction: shape", biome_type_fraction.shape)
    print("biome_type: shape", biome_type.shape)


    unique_elements, inverse_indices = np.unique(biome_type, return_inverse=True)
    max_indices = np.argmax(biome_type_fraction, axis=2)
    max_values = np.max(biome_type_fraction, axis=2)

    biome_type_th = np.where(max_values >= fraction_th, unique_elements[max_indices], np.nan)


    biome_type_th_without_nan = biome_type_th[~np.isnan(biome_type_th)]

    print(unique_elements)


    biome_type = biome_type_th
    biome_type = np.where(biome_type==-1, np.nan, biome_type)
    return biome_type, biome_type_fraction, nan_area


def linear_interpolate_BA_fraction(input_GDP_density, apply_biome_weight=True):


    i_start = -1
    i_end   = 7

    BT_C_GDP_list = []
    for i in range(i_start,i_end):
        if i==-1:
            region_name = "ocean"
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
        if i==0:
            region_name = "No biome"
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
        if i==1:
            region_name = "Boreal forest"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_AGRI.txt'
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
        if i==2:
            region_name = "Temperate forest"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_AGRI.txt'
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
        if i==3:
            region_name = "Tropical forest"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_TROP.txt'
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
            GDP_th = GDP_th_TROP
        if i==4:
            region_name = "Savanna"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_SAVA.txt'
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
            GDP_th = GDP_th_SAVA
        if i==5:
            region_name = "Peat"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_AGRI.txt'
            interpolated_values = np.full([tgt_ylen,tgt_xlen],np.nan)
        if i==6:
            region_name = "Agriculture"
            GDP_BA_file_path = '/home/tanada/analysis/study/fire_prediction/analysis/20240710_human_BA/images/txt/BA_fraction_vs_GDP_density_AGRI.txt'
            GDP_th = GDP_th_AGRI
        print(i)


        if i==6 or i==4 or i==3:

            fname_hist = f"hist_BA_vs_GDP_{region_name}.png"
            label = "20-data moving average"


            df = pd.read_csv(GDP_BA_file_path, sep=' ', header=None, names=['GDP_density', 'BA_fraction'])


            closest_to_1e4 = df.iloc[(df['GDP_density']-GDP_th).abs().argmin()]['BA_fraction']
            df.loc[df['GDP_density'] <= GDP_th, 'BA_fraction'] = closest_to_1e4


            df['GDP_density_ma'] = df['GDP_density'].rolling(window=20).mean()
            df['BA_fraction_ma'] = df['BA_fraction'].rolling(window=20).mean()


            if adjust_switch ==1:
                GDP_peak = df['GDP_density_ma'][np.argmax(df['BA_fraction_ma'])]
                print("GDP_peak={0:.3e}".format(GDP_peak))

                const_adjust = np.maximum(0, np.minimum(1, 1 - (np.log10(df['GDP_density_ma'])-np.log10(GDP_peak))/(np.log10(GDP_limit)-np.log10(GDP_peak))))
                df['BA_fraction_ma'] = df['BA_fraction_ma']*const_adjust

                fname_hist = "hist_BA_vs_GDP_limit{0:.1e}.png".format(GDP_limit)
                label = "adjust:GDP_limit={0:.1e}".format(GDP_limit)


            df = df.dropna()


            GDP_densities = df['GDP_density_ma'].values
            BA_fractions = df['BA_fraction_ma'].values

            input_GDP_densities = np.array(input_GDP_density)
            interpolated_values = np.interp(input_GDP_densities, GDP_densities, BA_fractions)


            f2_filename = GDP_BA_file_path.replace("vs_GDP_density_","vs_GDP_density_interpolated_")
            f2 = open(f2_filename,"w")
            f2.write("# GDP_density[$/km2] BA_frac\n")
            for g in range(0,len(GDP_densities)):
                str2 = "{0} {1}\n".format(GDP_densities[g],BA_fractions[g])
                f2.write(str2)
            print("saved,", f2_filename)
            f2.close()


            plt.figure(figsize=(10, 6))
            plt.plot(df['GDP_density'], df['BA_fraction'], 'o', label="org")
            plt.plot(df['GDP_density_ma'], df['BA_fraction_ma'], 'o', label=label)

            plt.xlabel('GDP Density')
            plt.ylabel('BA Fraction')
            plt.title('BA Fraction vs GDP Density')
            plt.xscale('log')
            plt.legend()
            plt.grid(True)
            plt.savefig(output_path+fname_hist)
            plt.close()


        interpolated_values = cv2.resize(interpolated_values, (tgt_xlen, tgt_ylen))

        BT_C_GDP_list.append(interpolated_values)


    if not apply_biome_weight:
        return interpolated_values


    print("biome_type_fraction :shape", biome_type_fraction.shape)
    print("BT_C_GDP :shape", np.array(interpolated_values).shape)
    BT_C_GDP_transposed = np.transpose(BT_C_GDP_list, (1,2,0))

    BT_C_GDP_weighted_sum = biome_type_fraction*BT_C_GDP_transposed

    BT_C_GDP_weighted_ave = np.nansum(BT_C_GDP_weighted_sum, axis=2) / np.nansum(biome_type_fraction, axis=2)
    print("BT_C_GDP_weighted_ave :shape", np.array(BT_C_GDP_weighted_ave).shape)


    return BT_C_GDP_weighted_ave


def variation_plot(x,y1,y2,title,fname):
    plt.rcParams["font.size"] = 20
    plt.rcParams["figure.figsize"] = [26, 6]
    plt.rcParams["figure.subplot.bottom"] = 0.3
    plt.rcParams["figure.subplot.left"] = 0.06
    plt.rcParams["figure.subplot.right"] = 0.97

    y_diff = np.array(y2)-np.array(y1)
    plt.errorbar(x, y_diff, xerr=None, yerr=None, capsize=5, fmt="o", ls="-", c = "black", markersize=10, markeredgecolor="black",label="Global BA diff (corrected-original)")


    plt.legend()
    plt.title(title)
    plt.xlabel("Date")
    plt.xticks(rotation=70)
    plt.ylabel("Burned Area [Mha]")

    plt.savefig(fname)
    plt.close()


LC_path  = "anc/LC_GLC2000/LC_720_360.npy"
GFED_regions_path = "anc/GFED/GFED_regions_720_360.npy"

biome_type_regions, biome_type_fraction, nan_area = get_biome_type_regions()


f1 = open(output_path+"variation_list_{0}.txt".format(adjust_str),"w")
f1.write("#YYYYMM BA_org BA_cor\n")


C_GDP_base_list = []
C_GDP_base_c_list = []
for BASE_YYYY in BASE_YYYY_list:
    input_GDP_density = np.load("./anc/GDP_density/output/GDP_density_{0}.npy".format(BASE_YYYY))

    C_GDP_base = linear_interpolate_BA_fraction(input_GDP_density, apply_biome_weight=True)
    C_GDP_base = cv2.resize(C_GDP_base, (tgt_xlen,tgt_ylen))
    C_GDP_base_list.append(C_GDP_base)


    C_GDP_base_c = linear_interpolate_BA_fraction(input_GDP_density, apply_biome_weight=False)
    C_GDP_base_c = cv2.resize(C_GDP_base_c, (tgt_xlen,tgt_ylen))
    C_GDP_base_c_list.append(C_GDP_base_c)

C_GDP_base = np.nanmean(C_GDP_base_list, axis=0)
C_GDP_base_c = np.nanmean(C_GDP_base_c_list, axis=0)


fname_C_GDP_base = output_path+"C_GDP_base_AGRI_{0}-{1}_{2}-{3}.bin".format(BASE_YYYY_list[0],BASE_YYYY_list[-1],128,256)
dl.output_binary(C_GDP_base_c,256,128,fname_C_GDP_base)
print("saved binary C_GDP_base,",fname_C_GDP_base)


YYYY_list = []
YYYYMM_list = []
global_sum_list = []
global_sum_corrected_list = []
GDP_density_list = []
C_GDP_list = []
CC_list = []
for YYYY in tgt_YYYY_list:
    YYYY = str(YYYY)

    if int(YYYY)>=2000:
        input_GDP_density = np.load("./anc/GDP_density/output/GDP_density_{0}.npy".format(YYYY))
        C_GDP = linear_interpolate_BA_fraction(input_GDP_density, apply_biome_weight=True)
        C_GDP = cv2.resize(C_GDP, (tgt_xlen,tgt_ylen))
        GDP_density = cv2.resize(input_GDP_density, (tgt_xlen,tgt_ylen))
        GDP_density_list.append(np.nansum(GDP_density))
        C_GDP_list.append(np.nansum(C_GDP))
        CC = C_GDP/C_GDP_base
        CC = np.nan_to_num(CC, nan=1, posinf=1, neginf=1)
        CC_list.append(np.nanmean(CC))
    else:
        input_GDP_density = np.load("./anc/GDP_density/output/GDP_density_{0}.npy".format(2000)) / 43.71
        C_GDP = linear_interpolate_BA_fraction(input_GDP_density, apply_biome_weight=True)
        C_GDP = cv2.resize(C_GDP, (tgt_xlen,tgt_ylen))
        GDP_density = cv2.resize(input_GDP_density, (tgt_xlen,tgt_ylen))
        GDP_density_list.append(np.nansum(GDP_density))
        C_GDP_list.append(np.nansum(C_GDP))
        CC = C_GDP/C_GDP_base
        CC = np.nan_to_num(CC, nan=1, posinf=1, neginf=1)
        CC_list.append(np.nanmean(CC))

    YYYY_list.append(YYYY)

    CC = cv2.resize(CC, (out_xlen,out_ylen))
    CC = CC


    plt.imshow(CC)
    plt.colorbar()
    plt.clim(0,2)
    plt.title(YYYY)
    plt.savefig(output_path+"CC_{0}".format(YYYY))
    plt.close()

    plt.imshow(C_GDP_base)
    plt.colorbar()

    plt.title(YYYY)
    plt.savefig(output_path+"C_GDP_base")
    plt.close()

    plt.imshow(C_GDP)
    plt.colorbar()

    plt.title(YYYY)
    plt.savefig(output_path+"C_GDP_{0}".format(YYYY))
    plt.close()

    for MM in tgt_MM_list:
        MM = str(MM).zfill(2)
        print(YYYY+MM)


        BA_monthly_path_list = glob.glob(input_path+"pred_BA_{0}.npy".format(YYYY+MM))
        if len(BA_monthly_path_list)>0:
            BA_monthly_path = BA_monthly_path_list[0]
        else:
            print("Not found", input_path+"pred_BA_{0}.npy".format(YYYY+MM))
            continue
        BA_monthly = np.load(BA_monthly_path)


        if not os.path.exists(output_path+"output/"):
            os.mkdir(output_path+"output/")
        np.save(output_path+"output/pred_BA_{0}.npy".format(YYYY+MM), BA_monthly*CC)


        km_per_px = 40000/out_xlen
        area_km2 = km_per_px**2
        area_ha  = area_km2*100
        area_Mha = area_ha/1e6
        lat_list = np.linspace(90,-90,out_ylen)
        lon_list = np.linspace(-180,180,out_xlen)
        LON, LAT = np.meshgrid(lon_list,lat_list)


        BA_monthly = BA_monthly*np.abs(np.cos(LAT/180*np.pi))*area_Mha


        BA_monthly_corrected = BA_monthly*CC


        BA_diff = BA_monthly_corrected - BA_monthly
        plt.imshow(BA_diff)
        plt.colorbar()
        plt.clim(-0.01,0.01)
        plt.title(YYYY+MM)
        plt.savefig(output_path+"BA_monthly_diff_{0}".format(YYYY+MM))
        plt.close()


        YYYYMM_list.append(YYYY+MM)
        global_sum_list.append(np.nansum(BA_monthly))
        global_sum_corrected_list.append(np.nansum(BA_monthly_corrected))

        string1 = "{0} {1:.4f} {2:.4f}\n".format(YYYY+MM,np.nansum(BA_monthly), np.nansum(BA_monthly_corrected))
        f1.write(string1)

fname_var= output_path+"/variation_pred_BA_{0}_GDP_corrected_{1}.png".format("global",adjust_str)
clim = [0,np.nanmax(np.array([np.nanmax(global_sum_list),np.nanmax(global_sum_corrected_list)]))]

variation_plot(YYYYMM_list,global_sum_list, global_sum_corrected_list,"global",fname_var)
plt.plot(YYYYMM_list,global_sum_list,"o-",c="black")
plt.plot(YYYYMM_list,global_sum_corrected_list,"o-",c="red")
plt.savefig("variation_test.png")
plt.close()

plt.plot(YYYY_list,GDP_density_list,"o-",c="black")
plt.savefig(output_path+"variation_GDP_density.png")
plt.close()
plt.plot(YYYY_list,C_GDP_list,"o-",c="black")
plt.savefig(output_path+"variation_C_GDP.png")
plt.close()
plt.plot(YYYY_list,CC_list,"o-",c="black")
plt.savefig(output_path+"variation_CC.png")
plt.close()
