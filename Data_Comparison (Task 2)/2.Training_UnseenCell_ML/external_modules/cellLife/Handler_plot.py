import pandas as pd
import numpy as np
import os
import json
from tqdm import tqdm
from .Raw_data_builder import generate_raw_data_cell_id
from .Sum_data_builder import load_sum_obj
import matplotlib.pyplot as plt 
import copy as copy
from scipy.optimize import curve_fit

def df_lists_for_plot(test_id, sum_data_path = "Sum/"):
    """
    This function is meant to generate a list of mulitple dataframes and cell names for plotting 
    Args:
    @test_id(string): The name of the test_ids you wish to load in.
    @sum_data_path(string): The location of the summary data.
    """
    cell_id_df = pd.read_csv("ICWERX_cells.csv", dtype=str)
    cell_id_df_sub = cell_id_df[cell_id_df["Test_id"] == test_id]
    cell_id_list = cell_id_df_sub["Cell_id"].values.tolist()
    df_sum_collection = dict()
    for i in range(len(cell_id_list)):
        cell_id = cell_id_list[i]
        json_filename = sum_data_path + cell_id + "_sum.json"
        newObj = load_sum_obj(json_filename)
        df_sum_collection[cell_id] = newObj.summary_data
        metadata = {"cell_type": cell_id_df_sub["Cell_type"].iloc[0], \
                    "temperature": cell_id_df_sub["Temperature"].iloc[0], "soc": cell_id_df_sub["SOC"].iloc[0]}
    return cell_id_list,  df_sum_collection, metadata

def plot_feature_single_test(cellNamesList, df_collection, feature_name, metadata, cIndex = 0, \
                                norm_opt = 'Normalized by Intial', norm_base = 1, variation = "Loss", fIndex = 0):
    """
    This function is meant to generate plots using different df_collection
    Args:
    @CellNamesList(list of strings): the list of cell names
    @df_collection(list of data frames): the list of data frames
    @feature_name(features): the features' name
    @metadata(struct with fields): "cell_type", "temperature", "soc"
    @norm_opt: 'Normalized by Intial' or 'Normalized' or 'Value'
    @norm_base: base value for normalization
    @variation: True or False
    @fIndex: figure index
    """
    ylabel_name_table = {"RPT0.2C_2_D_capacity":"0.2C Discharge Cycle 3 Capacity", \
        "RPT1C_2_D_capacity":"1C Discharge Cycle 3 Capacity", "Res_100%_RPT0.2C_2": "0.2C Discharge Cycle 3 High-Voltage Resistance",\
        "Res_100%_RPT1C_2": "1C Discharge Cycle 3 High-Voltage Resistance"}
    colorList=["royalblue", "rebeccaPurple", "darkorange", "black", "forestgreen", "mediumaquamarine"]

    total_cell_num = len(cellNamesList)
    #capValues = np.empty((total_cell_num,0))
  
    # total_cell_num = cellNamesList_ultra[1,-1] + 1
    for i in range(total_cell_num):
        df_featurized = df_collection[cellNamesList[i]]
        print("Featurized data of cell" + cellNamesList[i] + "lasts for" + str(len(df_featurized.iloc[:,0])) + "weeks")

        tempx = df_featurized["Calendar_Time(weeks)"].copy()
        tempy = df_featurized[feature_name].copy()
        
        tempx2 = tempx.to_numpy()
        tempy2 = tempy.to_numpy()

        tempx3 = np.reshape(tempx2, [1,-1])
        tempy3 = np.reshape(tempy2, [1,-1])

        timeVal, feature_post = feature_preprocessing(tempx3, tempy3, norm_opt, norm_base, variation)
        
        plt.figure(fIndex)
        plt.plot(timeVal, feature_post, color=colorList[cIndex], alpha=0.3)
        plt.xlabel("Weeks")
        if variation:
            plt.ylabel(ylabel_name_table[feature_name] + " Loss " + str(norm_opt))
        else:
            plt.ylabel(ylabel_name_table[feature_name] + " " + str(norm_opt))
        title_name = "Manufacture:{} Temp@{}degC SOC@{}%".format(metadata["cell_type"], metadata["temperature"], metadata["soc"])
        plt.title(title_name)
        #plt.figure(2)
        #plt.figure(figsize=(8, 8))
        plt.scatter(timeVal, feature_post, color=colorList[cIndex], alpha=0.3)

        plt.figure(fIndex+10)
        plt.loglog(timeVal, feature_post, linestyle='dashed', color=colorList[cIndex],alpha=0.3)
        plt.xlabel("Weeks")
        if variation == "Loss":
            plt.ylabel(ylabel_name_table[feature_name] + " Loss " + str(norm_opt))
        elif variation == "Gain":
            plt.ylabel(ylabel_name_table[feature_name] + " Gain " + str(norm_opt))
        else:
            plt.ylabel(ylabel_name_table[feature_name] + " " + str(norm_opt))
        plt.title(title_name)
        plt.scatter(timeVal, feature_post, color=colorList[cIndex], marker = "s", alpha=0.3)

def feature_preprocessing(x_in, y_in, norm_opt, norm_base, variation):
    """
    This function is meant to generate plots using different df_collection
    Args:
    @x_in(np array): the input 2D np array (matrix)
    @y_in(np array): the output 2D np array (matrix)
    @norm_opt(char): normalization opetion'Normalized by Intial' 
    @norm_base(int): the base used for normalization
    @variation(boolean value): to calculate the variations of each pts from the inital value
    """
    x_out = copy.deepcopy(x_in)
    y_out = copy.deepcopy(y_in)
    # Normalization
    if norm_opt == 'Value':
        y_out = y_in
    elif  norm_opt == 'Normalized by Intial':
        for i in range(len(y_in[0,:])):
            y_out[:,i:i+1] = np.divide(y_in[:,i:i+1], y_in[:,0:1])
    elif norm_opt == 'Normalized':
        y_out = y_in/norm_base
    else:
        raise Exception("Illegal Normalization Option")
    # step 2: take varaition
    y_out2 = copy.deepcopy(y_out)
    if variation == "Loss":
        y_out2 =  y_out[:,0:1] - y_out[:]
    elif variation == "Gain":
        y_out2 =  y_out[:] - y_out[:,0:1]
    else:
        y_out2 = y_out
    return x_out, y_out2

def plot_feature_multiple_tests(testid_list, feature_name, fIndex = 0, norm_opt = 'Normalized by Intial',\
     variation = "Loss", norm_base = 1, sum_data_path = "Sum/", plot_opt = "Regular"):

    cell_id_df = pd.read_csv("ICWERX_cells.csv", dtype=str)
    cell_id_df_single = cell_id_df[cell_id_df["Test_id"] == testid_list[0]]
    temperature = cell_id_df_single["Temperature"].iloc[0]
    soc = cell_id_df_single["SOC"].iloc[0]

    ylabel_name_table = {"RPT0.2C_2_D_capacity":"0.2C Discharge Capacity", "RPT1C_2_D_capacity":"1C Discharge Capacity", \
        "RPT0.2C_2_D_energy":"0.2C Discharge Energy", "RPT1C_2_D_energy":"1C Discharge Energy", \
        "Res_100%_RPT0.2C_2": "0.2C Discharge High-Volt Res",\
        "Res_100%_RPT1C_2": "1C Discharge High-Volt Res"}

    colorList = ["forestgreen", "royalblue", "rebeccaPurple", "darkorange", "mediumaquamarine", "black", "red"]
    shapeList = [">", "o", "s", "D", "*" ,"^", ">"]

    legend_list = [None]*len(testid_list)
    chemistry_list = [None]*len(testid_list)
    ph_y =  [None]*len(testid_list)

    plt.figure(fIndex)
    # if (temperature == 24) and (soc == 100):
    #     plt.xlim(0, 6)  # parameters for temp = 24, soc = 100, zoom out, both c/5 and 1c
    #     plt.ylim(-5, -1)  # parameters for temp = 24, soc = 100, zoom out, both c/5 and 1c
    #     #b = -5
    # if (temperature == 60) and (soc == 100):
    #     plt.xlim(0, 6)  # parameters for temp = 60, soc = 100, zoom out, both c/5 and 1c
    #     plt.ylim(-5, -1)  # parameters for temp = 60, soc = 100, zoom out, both c/5 and 1c
    #     #b = -3.25

    for j in range(len(testid_list)):

        cell_id_df_sub = cell_id_df[cell_id_df["Test_id"] == testid_list[j]]
        chemistry_list[j] = cell_id_df_sub["Cell_type"].iloc[0] + " " + \
            cell_id_df_sub["Cell_chemistry"].iloc[0] + " " +  cell_id_df_sub["Form_factor"].iloc[0]

        # plot_feature_single_test(cellNamesList, df_sum_collection, feature_list[27-1], metadata, cIndex = 0, fIndex = 10,\
        # norm_opt =  'Normalized by Intial', variation = True)

        cellNamesList, df_sum_collection, metadata = df_lists_for_plot(testid_list[j], sum_data_path = sum_data_path)  # input: manufacture/temperature/soc        
        time_axis_oiginal, df_featurized_matrix = feature_matrix_extractor(cellNamesList, df_sum_collection, feature_name)

        timeVal, feature_post_matrix = feature_preprocessing(time_axis_oiginal, df_featurized_matrix, norm_opt, norm_base, variation)
        feature_post_average = np.nanmean(feature_post_matrix, axis = 0)
        #feature_post_std = np.nanstd(feature_post_matrix, axis = 0)

        if plot_opt == "Loglog":
            ph_y[j] = plt.scatter(np.log(timeVal), np.log(feature_post_average), color=colorList[j], marker=shapeList[j])
            # ph_ref = plt.plot(np.log(timeVal), 0.5*np.log(timeVal), color=colorList[-1])
            p0 = 1, 1  # important ot set the initial values
            index = ~(np.isnan(timeVal)|np.isnan(feature_post_average))
            def f_fit(x, a, b): return a*pow(x,b)   # define a local function for curve fitting
            popt, pcov = curve_fit(f_fit, timeVal[index], feature_post_average[index], p0)
            legend_list[j] = chemistry_list[j] + " b = " + str(round(popt[1],2))
        elif plot_opt == "Regular":
            ph_y[j] = plt.scatter(timeVal, feature_post_average, color=colorList[j], marker=shapeList[j])
            # ph_ref = plt.plot(np.log(timeVal), 0.5*np.log(timeVal), color=colorList[-1])
            p0 = 1, 1  # important ot set the initial values
            index = ~(np.isnan(timeVal)|np.isnan(feature_post_average))
            legend_list[j] = chemistry_list[j]

    #plt.legend(ph_loglog + ph_ref, legend_list + ["Ref: a*t^0.5"])
    plt.legend(ph_y, legend_list, bbox_to_anchor = (1.85, 0.6), loc='center right')
    title_name = "Temp@{}degC SOC@{}%".format(temperature, soc)
    plt.title(title_name)
    # plt.xlim(0.2, 6) 
    # plt.ylim(-5, -1)

    if plot_opt == "Loglog":
        plt.xlabel("Log(Weeks)")
        if (variation == "Loss") | (variation == "Gain"):
            if norm_opt == 'Normalized by Intial':
                plt.ylabel("Log( " + ylabel_name_table[feature_name] + " " + variation + " Percentage" + ")")
            else:
                plt.ylabel("Log( " + ylabel_name_table[feature_name] + " " + variation + " Normalized" + ")")
        else:
            plt.ylabel( "Log( " + ylabel_name_table[feature_name] + " " + str(norm_opt) + ")")
    elif plot_opt == "Regular":
        plt.xlabel("Weeks")
        if (variation == "Loss") | (variation == "Gain"):
            if norm_opt == 'Normalized by Intial':
                plt.ylabel(ylabel_name_table[feature_name] + " " + variation + " Percentage")
            else:
                plt.ylabel(ylabel_name_table[feature_name] + " " + variation + " Normalized")
        else:
            plt.ylabel(ylabel_name_table[feature_name] + " " + str(norm_opt))



def feature_matrix_extractor(cellNamesList, df_sum_collection, feature_name):
    data_len = np.empty([len(cellNamesList)])
    for i in range(len(cellNamesList)):
        df_example = df_sum_collection[cellNamesList[i]]
        data_len[i] = len(df_example[feature_name])

    mat_size = int(max(data_len))
    df_featurized_matrix = np.empty([len(cellNamesList), mat_size])
    df_featurized_matrix[:] = np.NaN

    for i in range(len(cellNamesList)):
        temp_x = df_sum_collection[cellNamesList[i]][feature_name].to_numpy()[:mat_size]
        for k in range(len(temp_x)):
            df_featurized_matrix[i,k] = temp_x[k]

    time_axis_oiginal = df_sum_collection[cellNamesList[np.argmax(data_len)]]["Calendar_Time(weeks)"][:mat_size]

    return time_axis_oiginal, df_featurized_matrix

