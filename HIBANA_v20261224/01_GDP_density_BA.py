import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
from mymod import data_loader as dl
import glob
import os
import cv2
from osgeo import gdal
from matplotlib.colors import LogNorm
import h5py


YYYY_list = np.arange(2000,2021,1)

humid_switch = 0
arid_switch = 0


BORE_switch = 0
TEMP_switch = 0
TROP_switch = 0
SAVA_switch = 0
PEAT_switch = 0
AGRI_switch = 0
Global_switch = 1

GDP_max = 5e6
bin = 1000

images_dir = "images/"
output_dir = "output/"
if not os.path.exists(images_dir):
    os.mkdir(images_dir)


if not os.path.exists(output_dir):
    os.mkdir(output_dir)


GFED_regions_path = "./anc/GFED/GFED_regions_720_360.npy"
LC_path  = "./anc/LC_GLC2000/LC_720_360.npy"


TE_PRCT_climate_path_list = sorted(glob.glob("./anc/TE_climate/PRCT_climate*.npy"))
TE_PRCT_climate_list = []
for TE_PRCT_climate_path in TE_PRCT_climate_path_list:
    TE_PRCT_climate_list.append(np.load(TE_PRCT_climate_path))
R0 = np.nansum(TE_PRCT_climate_list,axis=0)
R0 = dl.left_right_switch(R0)
R0 = cv2.resize(R0, (1440,720))
plt.imshow(R0)
plt.colorbar(label="Precipitation [mm/year]")
plt.savefig(images_dir+"R0")
plt.close()


def GFED_loader(YYYY,MM):
    GFED_h5_path_list = glob.glob("anc/GFED/GFED5_Beta_monthly_"+ YYYY +".nc")


    if len(GFED_h5_path_list) >0:
        GFED_h5_path = GFED_h5_path_list[0]
        with h5py.File(GFED_h5_path, 'r') as f:
            try:
                if "GFED5" in GFED_h5_path:
                    basis_regions = np.array(f["basisregions"])
                    GFED = np.array(f["burned_area"][int(MM)-1])
                elif "GFED4" in GFED_h5_path:
                    basis_regions = np.array(f["ancill"]["basis_regions"])
                    GFED = np.array(f["burned_area"][MM]["burned_fraction"])

            except:
                print("No target dataset in GFED")
                quit()


        ylen,xlen = GFED.shape
        print(GFED_h5_path_list)
        print("x{0} y{1}".format(xlen,ylen))
        unit = "[Fraction of grid cell]"
        return GFED, basis_regions
    else:
        print("No GFED data... {0}".format("anc/GFED/*"+ YYYY +"*hdf5"))
        return None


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


    return biome_type


GFED,basis_regions = GFED_loader("2003","01")
plt.imshow(basis_regions)
plt.colorbar()
plt.savefig(images_dir+"GFED_basis")
plt.close()


LULC_path = sorted(glob.glob(LC_path))[0]
LULC = np.load(LULC_path)

ylen,xlen = LULC.shape
print("x{0} y{1}".format(xlen,ylen))
unit = "[dimenhusionless]"
print(LULC.dtype)
BARE_ART_mask = np.where((LULC==19) | (LULC==22), np.nan, 1)
BARE_ART_mask = cv2.resize(BARE_ART_mask, (1440,720))


biome_type_regions = get_biome_type_regions()
BORE_mask = np.where(biome_type_regions==1,1,np.nan)
TEMP_mask = np.where(biome_type_regions==2,1,np.nan)
TROP_mask = np.where(biome_type_regions==3,1,np.nan)
SAVA_mask = np.where(biome_type_regions==4,1,np.nan)
PEAT_mask = np.where(biome_type_regions==5,1,np.nan)
AGRI_mask = np.where(biome_type_regions==6,1,np.nan)


GDP_density_list = []
total_burned_area_km2_list = []
pixel_areas_list = []

BA_change_list = []
GDP_density_change_list = []
for YYYY in YYYY_list:
    print(YYYY)

    if YYYY<2021:
        gdp_file_path = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}.tif'.format(YYYY)

        GDP = gdal.Open(gdp_file_path)
        GDP = GDP.ReadAsArray()
    else:
        gdp_file_path = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}_ssp5.tif'.format(YYYY)
        if os.path.exists(gdp_file_path):
            GDP = gdal.Open(gdp_file_path)
            GDP = GDP.ReadAsArray()
        else:
            YYYY_before = (YYYY // 5) * 5
            YYYY_after  = YYYY_before + 5
            YYYY_dif1 = YYYY-YYYY_before
            YYYY_dif2 = 5-YYYY_dif1
            print(f"Year: {YYYY}, Previous: {YYYY_before}, Next: {YYYY_after}")
            if YYYY<2025:
                gdp_file_before_path = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}.tif'.format(YYYY_before)
                gdp_file_after_path  = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}_ssp5.tif'.format(YYYY_after)
            else:
                gdp_file_before_path = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}_ssp5.tif'.format(YYYY_before)
                gdp_file_after_path  = './anc/GDP_map/GDP_025d_2000-2100_Wang/GDP{0}_ssp5.tif'.format(YYYY_after)
            gdp_before = gdal.Open(gdp_file_before_path)
            gdp_before = gdp_before.ReadAsArray()
            gdp_after  = gdal.Open(gdp_file_after_path)
            gdp_after = gdp_after.ReadAsArray()
            print(YYYY_dif1,YYYY_dif2)

            GDP = (gdp_before*YYYY_dif2 + gdp_after*YYYY_dif1)/5


    if int(YYYY)>=2002 and int(YYYY)<=2020:
        burned_area_file_path = './anc/GFED/GFED5_Beta_monthly_{0}.nc'.format(YYYY)
    else:
        burned_area_file_path = './anc/GFED/GFED5_Beta_monthly_{0}.nc'.format(2005)


    burned_area_tmp = nc.Dataset(burned_area_file_path)
    burned_area = burned_area_tmp.variables['burned_area'][:]
    burned_area_sum = np.sum(burned_area, axis=0)


    km_per_px = 6371*2*np.pi/burned_area_sum.shape[1]
    area_km2 = km_per_px**2
    area_ha  = area_km2*100
    area_Mha = area_ha/1e6


    lat_list = np.linspace(90,-90,720)
    lon_list = np.linspace(-180,180,1440)
    LON, LAT = np.meshgrid(lon_list,lat_list)
    pixel_areas = np.abs(np.cos(LAT/180*np.pi))*area_km2


    total_burned_area_km2 = burned_area_sum * pixel_areas
    total_burned_area_km2 = np.where(basis_regions==0,np.nan,total_burned_area_km2)

    plt.imshow(total_burned_area_km2)
    plt.colorbar()
    plt.savefig(images_dir+"BA/BA_{0}".format(YYYY))
    plt.close()


    GDP_density = GDP / pixel_areas
    GDP_density = np.where(basis_regions==0,np.nan,GDP_density)

    log_norm = LogNorm(vmin=np.nanmin(0.1),vmax=np.nanmax(GDP_density))
    plt.imshow(GDP_density, norm=log_norm)
    plt.colorbar()
    plt.savefig(images_dir+"GDP_density/GDP_density_{0}".format(YYYY))
    plt.close()


    GDP_density = np.where(GDP_density>0, GDP_density, 0)
    fname_GDP = output_dir+"GDP_density_{0}_{1}-{2}.bin".format(YYYY,128,256)
    dl.output_binary(GDP_density,256,128,fname_GDP)


    if YYYY == YYYY_list[0]:
        BA_prev = total_burned_area_km2
        GDP_density_prev = GDP_density
    else:
        BA_change_list.append(total_burned_area_km2 - BA_prev)
        GDP_density_change_list.append(GDP_density - GDP_density_prev)
        BA_prev = total_burned_area_km2
        GDP_density_prev = GDP_density


    if BORE_switch == 1:
        mask = cv2.resize(BORE_mask, (1440,720))
    if TEMP_switch == 1:
        mask = cv2.resize(TEMP_mask, (1440,720))
    if TROP_switch == 1:
        mask = cv2.resize(TROP_mask, (1440,720))
    if SAVA_switch == 1:
        mask = cv2.resize(SAVA_mask, (1440,720))
    if PEAT_switch == 1:
        mask = cv2.resize(PEAT_mask, (1440,720))
    if AGRI_switch == 1:
        mask = cv2.resize(AGRI_mask, (1440,720))
    if Global_switch!=1:
        mask = dl.left_right_switch(mask)

        GDP_density *= mask
        total_burned_area_km2 *= mask
        pixel_areas *= mask


    GDP_density_list.append(GDP_density)
    total_burned_area_km2_list.append(total_burned_area_km2)
    pixel_areas_list.append(pixel_areas)


BA_change_ave = np.nanmean(BA_change_list, axis=0)
GDP_density_change_ave = np.nanmean(GDP_density_change_list, axis=0)
plt.imshow(BA_change_ave, cmap="jet")
plt.colorbar(label="Burned Area Trend [km2/yr]")
plt.title("Burned Area Trend [km2/yr]")
plt.clim(-10,10)
plt.savefig("BA_change_ave_{0}_{1}".format(YYYY_list[0],YYYY_list[-1]))

plt.close()

plt.imshow(GDP_density_change_ave, cmap="jet")
plt.colorbar(label="GDP Density Trend [$/km2/yr]")
plt.title("GDP Density Trend [$/km2/yr]")
plt.clim(-1e4,1e4)
plt.savefig("GDP_density_change_ave_{0}_{1}".format(YYYY_list[0],YYYY_list[-1]))

plt.close()


GDP_density_flat = np.array(GDP_density_list).flatten()
total_burned_area_flat = np.array(total_burned_area_km2_list).flatten()
pixel_areas_flat = np.array(pixel_areas_list).flatten()


df = pd.DataFrame({'GDP_density': GDP_density_flat, 'Burned_area': total_burned_area_flat, 'Pixel_area': pixel_areas_flat})


df = df.replace([np.inf, -np.inf], np.nan).dropna()


GDP_max = np.nanmax(df['GDP_density'])
df['GDP_density_normalized'] = df['GDP_density'].clip(upper=GDP_max)


bins = np.logspace(-3, np.log(GDP_max), bin)

df['GDP_bin_normalized'] = pd.cut(df['GDP_density_normalized'], bins)


bin_stats_normalized = df.groupby('GDP_bin_normalized').agg({'Burned_area': 'sum', 'Pixel_area': 'sum'})
bin_stats_normalized['Burned_area_ratio'] = bin_stats_normalized['Burned_area'] / bin_stats_normalized['Pixel_area']


if BORE_switch == 1:
    fname = "BA_fraction_vs_GDP_density_BORE.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'
elif TEMP_switch == 1:
    fname = "BA_fraction_vs_GDP_density_TEMP.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'
elif TROP_switch == 1:
    fname = "BA_fraction_vs_GDP_density_TROP.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'
elif SAVA_switch == 1:
    fname = "BA_fraction_vs_GDP_density_SAVA.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'
elif PEAT_switch == 1:
    fname = "BA_fraction_vs_GDP_density_PEAT.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'
elif AGRI_switch == 1:
    fname = "BA_fraction_vs_GDP_density_AGRI.png"
    title = 'Burned Area Ratio vs GDP Density (Normalized)'


plt.figure(figsize=(12, 6))
plt.plot(bin_stats_normalized.index.categories.mid[:-1], bin_stats_normalized['Burned_area_ratio'][:-1], marker='o', linestyle='-', c="black")
plt.xlabel('GDP Density ($/km²)')
plt.ylabel('Burned Area Ratio (Burned Area / Total Area)')
plt.title(title)

plt.grid(True)

plt.ylim(0,)
plt.xlim(0,1e6)
plt.savefig(images_dir+fname)
plt.close()


plt.figure(figsize=(12, 6))
plt.plot(bin_stats_normalized.index.categories.mid[:-1], bin_stats_normalized['Burned_area_ratio'][:-1], marker='o', linestyle='-', c="black")
plt.xlabel('GDP Density ($/km²)')
plt.ylabel('Burned Area Ratio (Burned Area / Total Area)')
plt.title(title)
plt.xscale('log')
plt.grid(True)

plt.ylim(0,)
plt.xlim(1e-3,1e9)
plt.savefig(images_dir+fname.replace(".png","_log.png"))
plt.close()

f1 = open(images_dir+"txt/"+fname.replace("png","txt"), "w")
for i in range(0,len(bin_stats_normalized['Burned_area_ratio'][:-1])):
    string1 = "{0:.5e} {1:.4f}\n".format(bin_stats_normalized.index.categories.mid[:-1][i],bin_stats_normalized['Burned_area_ratio'][:-1][i])
    f1.write(string1)
f1.close()


fname = "hist_GDP_density.png"
plt.figure(figsize=(12, 6))
plt.hist(GDP_density_flat, bins=bins, edgecolor="black", alpha=0.1)
plt.xlabel('GDP Density ($/km²)')
plt.ylabel('Histogram')
plt.xscale('log')
plt.title("GDP Density Histogram ({0}-{1})".format(YYYY_list[0],YYYY_list[-1]))
plt.xlim(1e-3,1e9)
plt.savefig(images_dir+fname)

plt.close()
