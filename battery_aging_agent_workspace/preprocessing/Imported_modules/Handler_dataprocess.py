import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, LeaveOneOut, KFold
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from itertools import combinations

def data_prep(folder_name, file_name):
    # Preprocess the data
    error_log = []

    # Change to the subfolder
    subfolder = os.path.join(folder_name, 'Summary')
    os.chdir(subfolder)

    # Get the list of all CSV files in the subfolder
    csv_files = [file for file in os.listdir() if file.endswith('.csv')]

    # Initialize an empty DataFrame to store the stacked data
    stacked_table = pd.DataFrame()

    # Loop through all CSV files
    for csv_file in csv_files:
        # Read the CSV file as a DataFrame
        temp_table = pd.read_csv(csv_file)

        # Add a new column with the CSV file name
        temp_table['Cell_id'] = csv_file

        # Move the new column to the first position
        columns = ['Cell_id'] + temp_table.columns[:-1].tolist()
        temp_table = temp_table[columns]

        if not stacked_table.empty:
            # Get the common column names
            common_cols = stacked_table.columns.intersection(temp_table.columns)

            # Select only the common columns from each DataFrame
            stacked_table = stacked_table[common_cols]
            temp_table = temp_table[common_cols]

            # Stack the two DataFrames vertically
            stacked_table = pd.concat([stacked_table, temp_table], ignore_index=True)
        else:
            stacked_table = temp_table

    # Change back to the original folder
    os.chdir('..')
    os.chdir('..')

    # Read the ICWERX_cells - Sheet1.csv file
    df_info = pd.read_csv('ICWERX_cells.csv')

    # Get the number of rows in stacked_table
    num_rows = stacked_table.shape[0]

    # Preallocate arrays for Temperature and SOC
    Temperature = np.zeros(num_rows)
    SOC = np.zeros(num_rows)

    # Loop through every row of stacked_table
    for i in range(num_rows):
        # Get the Cell_id from the current row
        current_cell_id = stacked_table.loc[i, 'Cell_id']

        # Convert df_info.Cell_id to string if it's not already a string
        if not isinstance(df_info.Cell_id, str):
            df_info.Cell_id = df_info.Cell_id.astype(str)

        # Compare the first 6 characters of the file names
        idx = df_info.Cell_id.str[:6] == current_cell_id[:6]

        # Check if there's one and only one result
        if idx.sum() != 1:
            raise ValueError('No match or multiple matches found for the file name. Please check the data.')

        # Get Temperature and SOC information
        Temperature[i] = df_info.loc[idx, 'Temperature'].values[0]
        SOC[i] = df_info.loc[idx, 'SOC'].values[0]

    # Add Temperature and SOC as extra columns in stacked_table
    stacked_table['Temperature'] = Temperature
    stacked_table['SOC'] = SOC

    # Get the number of rows in stacked_table
    num_rows = stacked_table.shape[0]

    # Initialize an array to store the integers
    integers = np.zeros(num_rows, dtype=int)

    # Loop through every row of stacked_table
    for i in range(num_rows):
        # Get the Cell_id from the current row
        current_file_name = stacked_table.loc[i, 'Cell_id']

        # Extract the part before the "."
        part_before_dot = os.path.splitext(current_file_name)[0]

        # Convert the extracted part to an integer
        integers[i] = int(part_before_dot)

    # Replace the 'Cell_id' column of stacked_table with the integers
    stacked_table['Cell_id'] = integers

    # Handle some data error for the "Panasonic NCR18650GA" data
    if folder_name == "Panasonic NCR18650GA":
        # Find the indices of the rows that meet the first condition
        idx1 = (stacked_table['Calendar_DateTime(days)'] == 10) & (stacked_table['SOC'] == 100) & (stacked_table['Temperature'] == 60)

        # Find the indices of the rows that meet the second condition
        idx2 = (stacked_table['Calendar_DateTime(days)'] == 10) & (stacked_table['SOC'] == 50) & (stacked_table['Temperature'] == 60)

        # Check if there are 6 rows for each condition
        if idx1.sum() == 6 and idx2.sum() == 6:
            # Get the names of the rest of the columns (excluding Calendar_DateTime(days), SOC, and Temperature)
            rest_of_columns = stacked_table.columns[~stacked_table.columns.isin(['Calendar_DateTime(days)', 'SOC', 'Temperature', 'Cell_id'])]

            # Swap the rest of the column data for these rows
            temp_data = stacked_table.loc[idx1, rest_of_columns].copy()
            stacked_table.loc[idx1, rest_of_columns] = stacked_table.loc[idx2, rest_of_columns].values
            stacked_table.loc[idx2, rest_of_columns] = temp_data.values
        else:
            raise ValueError('There are not exactly 6 rows that satisfy each condition.')

    # Plot the curve per cell
    # Extract unique Cell_id, SOC, and Temperature values
    unique_Cell_id = stacked_table['Cell_id'].unique()
    unique_SOC = stacked_table['SOC'].unique()
    unique_Temperature = stacked_table['Temperature'].unique()

    # Create a new figure
    plt.figure()

    # Loop through each unique Cell_id, SOC, and Temperature combination
    for cell_id in unique_Cell_id:
        for SOC in unique_SOC:
            for temperature in unique_Temperature:
                # Extract data for the current Cell_id, SOC, and Temperature combination
                mask = (stacked_table['Cell_id'] == cell_id) & (stacked_table['SOC'] == SOC) & (stacked_table['Temperature'] == temperature)
                current_data = stacked_table[mask]

                # Check if there's data for the current combination
                if len(current_data) > 0:
                    # Plot Calendar_DateTime(days) versus RPT0.2C_2_D_capacity
                    plt.plot(current_data['Calendar_DateTime(days)'], current_data['RPT0.2C_2_D_capacity'], label=f"Cell_id: {cell_id}, SOC: {SOC:.2f}, Temp: {temperature:.2f}")

    # Configure plot appearance
    plt.xlabel('Calendar_DateTime(days)')
    plt.ylabel('RPT0.2C_2_D_capacity')
    plt.title('Calendar_DateTime(days) vs RPT0.2C_2_D_capacity for different Cell_id, SOC, and Temperature combinations')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Each SOC temperature combination, average the data out
    unique_temp_SOC = stacked_table[['Temperature', 'SOC']].drop_duplicates()

    # Initialize the result table
    averaged_table = pd.DataFrame()

    # Loop through each unique Temperature and SOC combination
    for i in range(unique_temp_SOC.shape[0]):
        temp = unique_temp_SOC.iloc[i, 0]
        SOC = unique_temp_SOC.iloc[i, 1]
        
        # Get the rows with the same Temperature and SOC
        same_temp_SOC = stacked_table[(stacked_table['Temperature'] == temp) & (stacked_table['SOC'] == SOC)]
        
        # Get the first Cell_id
        first_cell_id = same_temp_SOC['Cell_id'].iloc[0]
        
        # Loop through each unique diag_num in the same_temp_SOC
        unique_diag_num = same_temp_SOC['diag_num'].unique()
        for j in range(len(unique_diag_num)):
            diag_num = unique_diag_num[j]
            
            # Get the rows with the same diag_num
            same_diag_num = same_temp_SOC[same_temp_SOC['diag_num'] == diag_num]
            
            # Average the rest of the columns, except Cell_id
            other_columns = same_diag_num.columns[~same_diag_num.columns.isin(['Temperature', 'SOC', 'Cell_id', 'diag_num'])]
            averaged_row = same_diag_num[other_columns].mean(numeric_only=True).to_frame().T
            
            # Assign the first Cell_id to the Cell_id column
            averaged_row['Cell_id'] = first_cell_id
            
            # Assign the Temperature, SOC, and diag_num values
            averaged_row['Temperature'] = temp
            averaged_row['SOC'] = SOC
            averaged_row['diag_num'] = diag_num
            
            # Append the averaged row to the result table
            averaged_table = pd.concat([averaged_table, averaged_row], ignore_index=True)

    #averaged_col_names = ['mean_' + col for col in other_columns]
    #new_col_names = stacked_table.columns.to_list()
    #new_col_names = [col if col not in other_columns else 'mean_' + col for col in new_col_names]
    #filtered_stacked_table = averaged_table[new_col_names]
    filtered_stacked_table = averaged_table

    # Add temperature column
    filtered_stacked_table['TdegK'] = filtered_stacked_table['Temperature'] + 273

    # Add many columns
    filtered_stacked_table['q_ini'] = np.nan
    unique_cell_ids = filtered_stacked_table['Cell_id'].unique()

    # Loop through each unique Cell_id
    for cell_id in unique_cell_ids:
        try:
            # Find the row where diag_num equals to 0 for the current Cell_id
            row_idx = filtered_stacked_table[(filtered_stacked_table['Cell_id'] == cell_id) & (filtered_stacked_table['diag_num'] == 0)].index[0]

            # Get the initial capacity from the mean_RPT0_2C_2_D_capacity column
            q_ini = filtered_stacked_table.loc[row_idx, 'RPT0.2C_2_D_capacity']

            # Assign the initial capacity to all rows with the current Cell_id
            filtered_stacked_table.loc[filtered_stacked_table['Cell_id'] == cell_id, 'q_ini'] = q_ini
        except:
            raise ValueError(str(cell_id) + " has problem")

    # Calculate qdis and qloss columns
    filtered_stacked_table['qloss'] = np.abs(filtered_stacked_table['q_ini'] - filtered_stacked_table['RPT0.2C_2_D_capacity']) / filtered_stacked_table['q_ini']
    filtered_stacked_table['qdis'] = 1 - filtered_stacked_table['qloss']

    # Check if there are any values outside the range [0, 1] in qdis column
    if any((filtered_stacked_table['qdis'] < 0) | (filtered_stacked_table['qdis'] > 1)):
        raise ValueError('There is an error in the qdis column. Some values are outside the range [0, 1].')

    # Rename the 'Cell_id' column to 'cellNum'
    filtered_stacked_table.rename(columns={'Cell_id': 'cellNum', 'SOC': 'SOC', 'Temperature': 'Temperature', 'Calendar_DateTime(days)': 't'}, inplace=True)

    # Scale the 'SOC' column by 100
    filtered_stacked_table['SOC'] = filtered_stacked_table['SOC'] / 100

    x_a = lambda SOC: 8.5e-3 + SOC * (7.8e-1 - 8.5e-3)

    # U_a: graphite to lithium open circuit potential as a function of x_a
    U_a = lambda x_a: 0.6379 + 0.5416 * np.exp(-305.5309 * x_a) + 0.044 * np.tanh(-1 * (x_a - 0.1958) / 0.1088) - 0.1978 * np.tanh((x_a - 1.0571) / 0.0854) - 0.6875 * np.tanh((x_a + 0.0117) / 0.0529) - 0.0175 * np.tanh((x_a - 0.5692) / 0.0875)

    # Add a column to the table:
    filtered_stacked_table['U_a'] = U_a(x_a(filtered_stacked_table['SOC']))

    # add the chemistry name which are cell types
    colNames = ['Panasonic NCR18650GA', 'Panasonic NCR18650B', 'Ultralife UBP001', 'Sony-Murata US18650VTC6', 'K2 Energy LFP18650P', 'Tenergy 302030', 'K2 Energy LFP18650E']
    #colNames = ['Panasonic NCR18650GA', 'Sony-Murata US18650VTC6', 'K2 Energy LFP18650P', 'K2 Energy LFP18650E']
    filtered_stacked_table = add_extra_columns(filtered_stacked_table, folder_name, colNames)

    # Save everything
    data = filtered_stacked_table

    # Plot the averaged curve
    unique_SOC = filtered_stacked_table['SOC'].unique()
    unique_Temperature = filtered_stacked_table['Temperature'].unique()

    # Create a new figure
    plt.figure(2)

    # Loop through each unique SOC and Temperature combination
    for SOC in unique_SOC:
        for Temperature in unique_Temperature:
            # Extract data for the current SOC and Temperature combination
            mask = (filtered_stacked_table['SOC'] == SOC) & (filtered_stacked_table['Temperature'] == Temperature)
            current_data = filtered_stacked_table[mask]

            # Check if there's data for the current combination
            if len(current_data) > 0:
                # Plot t versus q_dis
                plt.plot(current_data['t'], current_data['qdis'], label=f'SOC: {SOC:.2f}, Temp: {Temperature:.2f}')

    # Configure plot appearance
    plt.xlabel('t')
    plt.ylabel('q_dis')
    plt.title('t vs q_dis for different SOC and Temperature combinations')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Save the stacked_table to a .mat file
    data.to_csv(file_name+".csv", index=False)
    return data

def interpolate_and_insert_rows(data, model_deg_freedom):
    """
    Interpolates and inserts rows in a table based on specified conditions.

    Parameters:
        data (DataFrame): The input table as a pandas DataFrame.
        model_deg_freedom (int): The desired minimum number of rows for each 'cellNum'.

    Returns:
        DataFrame: The modified DataFrame with interpolated and inserted rows.
    """
    # Get unique cellNum values
    unique_cells = data['cellNum'].unique()

    for cell_num in unique_cells:
        # Select rows for the current cellNum
        current_cell_data = data[data['cellNum'] == cell_num]

        # Sort current_cell_data by 't' column in ascending order
        current_cell_data = current_cell_data.sort_values(by='t')

        # Check if the number of rows is less than 1 + model_deg_freedom
        while len(current_cell_data) < model_deg_freedom + 1:
            # Find the two points with the largest difference in 't'
            max_diff_idx = np.argmax(np.diff(current_cell_data['t']))

            # Get the rows before and after the maximum difference
            row1 = current_cell_data.iloc[max_diff_idx]
            row2 = current_cell_data.iloc[max_diff_idx + 1]

            # Calculate the new row to insert
            new_row = pd.DataFrame()
            new_row['t'] = [(row1['t'] + row2['t']) / 2]
            new_row['cellNum'] = [cell_num]
            new_row['q_ini'] = [(row1['q_ini'] + row2['q_ini']) / 2]
            new_row['qloss'] = [(row1['qloss'] + row2['qloss']) / 2]
            new_row['qdis'] = [(row1['qdis'] + row2['qdis']) / 2]

            # Copy the values from the nearest row in the metric of 't' for other columns
            columns_to_copy = [col for col in data.columns if col not in ['t', 'cellNum', 'q_ini', 'qloss', 'qdis']]
            for col in columns_to_copy:
                nearest_row_idx = np.argmin(np.abs(current_cell_data['t'] - new_row['t'].iloc[0]))
                new_row[col] = [current_cell_data[col].iloc[nearest_row_idx]]

            # Insert the new row to current_cell_data
            current_cell_data = pd.concat([current_cell_data.iloc[:max_diff_idx+1], new_row, current_cell_data.iloc[max_diff_idx+1:]])

        # Reorder 'diag_num' column in the ascending sequence of 't', starting from 0
        current_cell_data = current_cell_data.sort_values(by='t')
        current_cell_data['diag_num'] = np.arange(len(current_cell_data))

        # Replace the modified data for the current cellNum in the original 'data' table
        data = data[data['cellNum'] != cell_num]
        data = pd.concat([data, current_cell_data])

    return data

def add_extra_columns(data_to_frame, Cell_type, colNames):
    # Initialize the data to be added
    new_data = np.zeros((data_to_frame.shape[0], len(colNames)))

    # Add the data to the DataFrame
    for colName in colNames:
        data_to_frame[colName] = new_data[:, colNames.index(colName)]

    # Assign the value 1 to the specific column
    data_to_frame[Cell_type] = 1

    return data_to_frame


def assemble_invariant_data(data):
    invariant_data = pd.DataFrame()
    cellNums = data['cellNum'].values
    dataVars = data.columns.tolist()

    for dataVar in dataVars:
        var_data = data[dataVar].values
        invariant_var_data = []
        for cellNum in np.unique(cellNums):
            mask = cellNums == cellNum
            cell_data = var_data[mask]
            invariant_var_data.extend(np.unique(cell_data).tolist())
        
        if len(invariant_var_data) == len(np.unique(cellNums)):
            invariant_data[dataVar] = invariant_var_data
    
    return invariant_data

def plot_capacity_fits(x, fitResults, data_table, plotOpt):
    # Plots the predictions from various models, stored in their corresponding
    # fitResult struct, versus the given x variable. Various plot settings are
    # stored in the plotOpt struct. Each data series is specified by a unique
    # value of cellNums. This plotting assumes each model was trained on the
    # same training data.
    # plotOpt (dict):
    #   labels (list of str): label for each model for legend
    #   colors (list): list of color specifications for each model
    #   xlabel (str): x axis label
    #   ylabel (str): y axis label
    #   title (str): title
    #   layout (str): specifies layout
    #       'single axis': all data series plotted on one axis
    #       'individual plots': each data series is plotted on its own axis
    #   confidenceInterval (array): sets the upper and lower percentiles for
    #       plotting shaded confidence intervals
    
    fig, axs = plt.subplots()
    t = fig.add_subplot(111)
    # Set some flags for plot options
    flag_individualPlots, flag_CI = setFlags(plotOpt)
    # Create single set of axes for all data series
    if not flag_individualPlots:
        axs = fig.add_subplot(1, 1, 1)
    # Iterate through the data series
    cellNums = data_table['cellNum']
    for cellNum in np.unique(cellNums):
        if flag_individualPlots:
            # create new axes for each data series
            axs = fig.add_subplot(1, 1, 1)
        mask = cellNums == cellNum  
        # gobjects var for line objects to make a clean legend:
        lines = []
        # Plot training data:
        lines.append(axs.plot(x[mask], fitResults['y'][mask], 'ok', markerfacecolor='k', markersize=6, label='Data')[0])
        # Plot predictions from each model: 
        
        fitResult = fitResults
        cell_data = data_table[mask]
        if cell_data['Panasonic NCR18650GA'].any():
            color = plotOpt['colors'][0]
            cell_Type = 'Panasonic NCR18650GA'
        elif cell_data['Sony-Murata US18650VTC6'].any():
            color = plotOpt['colors'][1]
            cell_Type = 'Sony-Murata US18650VTC6'
        elif cell_data['K2 Energy LFP18650P'].any():
            color = plotOpt['colors'][2]
            cell_Type = 'K2 Energy LFP18650P'
        elif cell_data['K2 Energy LFP18650E'].any():
            color = plotOpt['colors'][3]
            cell_Type = 'K2 Energy LFP18650E'
        elif cell_data['Ultralife UBP001'].any():
            color = plotOpt['colors'][4]
            cell_Type = 'Ultralife UBP001'
        elif cell_data['Panasonic NCR18650B'].any():
            color = plotOpt['colors'][5]
            cell_Type = 'Panasonic NCR18650B'
        elif cell_data['Tenergy 302030'].any():
            color = plotOpt['colors'][6]
            cell_Type = 'Tenergy 302030'
        label = plotOpt['labels']
        x_cell = x[mask]
        y_fit_cell = fitResult['y_fit'][mask]
        R_cell = fitResult['R'][mask]
        
        # Prediction:
        lines.append(axs.plot(x_cell, y_fit_cell, '-', color=color, label=label, linewidth=1.5)[0])
        if flag_CI and fitResult['y_fit_boot'] is not None:
            y_fit_CI, R_CI = getConfidenceInterval(fitResult['y_fit_boot'][mask, :], fitResult['R_boot'][mask, :], plotOpt['confidenceInterval'])
            # Set up shading vars:
            x_combined = np.concatenate([x_cell, np.flip(x_cell)])
            y_combined = np.concatenate([y_fit_CI[:, 0], np.flip(y_fit_CI[:, 1])])
            # Plot the shaded confidence interval:
            axs.fill_between(x_combined, y_combined, color=color, alpha=0.15, edgecolor='none')
        # Residual error:
        axs2 = axs.twinx()
        axs2.plot(x[mask], R_cell, '-', color=color, linewidth=1.5)
        if flag_CI and fitResult['y_fit_boot'] is not None:
            y_combined = np.concatenate([R_CI[:, 0], np.flip(R_CI[:, 1])])
            axs2.fill_between(x_combined, y_combined, color=color, alpha=0.15, edgecolor='none')
        # Plot decorations for individual plots
        if flag_individualPlots:
            # Only put legend on first plot
            if cellNum == cellNums[0]:
                axs.legend(lines, loc='lower left')
            # Individual plot title:
            cell_data = data_table[mask]
            axs.set_title(f"{np.array(cell_data['Temperature'])[0]} °C, {np.array(cell_data['SOC'])[0] * 100}% SOC \n {cell_Type}")
            # Decorate and format the plots:
            decoratePlots(axs, axs2, plotOpt)
        # Plot decorations, single axis
        if not flag_individualPlots:
            labels = [line.get_label() for line in lines]
            axs.legend(lines, labels, loc='lower left')
            decoratePlots(axs, axs2, plotOpt)
        t.set_title(plotOpt['title'])
        plt.show()

def createAxes():
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    return ax1, ax2

def setFlags(plotOpt):
    if 'layout' in plotOpt:
        if plotOpt['layout'] == 'individual axes':
            flag_individualPlots = True
        else:
            flag_individualPlots = False
    else:
        # default single axis, do nothing
        flag_individualPlots = False
    if 'confidenceInterval' in plotOpt:
        if plotOpt['confidenceInterval']:
            flag_CI = True
        else:
            flag_CI = False
    else:
        flag_CI = False
    return flag_individualPlots, flag_CI

def getConfidenceInterval(y_fit_boot, R_boot, confidenceInterval):
    # Sum the residuals to get total error for each bootstrapped prediction:
    sumR_boot = np.sum(R_boot, axis=0)
    # Get the indices at the specified percentiles:
    sumR_CI = np.percentile(sumR_boot, confidenceInterval)
    idx_lb = np.abs(sumR_boot - sumR_CI[0]).argmin()
    idx_ub = np.abs(sumR_boot - sumR_CI[1]).argmin()
    # Assemble outputs:
    y_fit_CI = np.concatenate((y_fit_boot[:, idx_lb][:, None], y_fit_boot[:, idx_ub][:, None]), axis=1)
    R_CI = np.concatenate((R_boot[:, idx_lb][:, None], R_boot[:, idx_ub][:, None]), axis=1)
    return y_fit_CI, R_CI

def decoratePlots(ax1, ax2, plotOpt):
    ax1.set_xlabel(plotOpt['xlabel'])
    ax2.set_xlabel(plotOpt['xlabel'])
    ax1.set_ylabel(plotOpt['ylabel'])
    ax2.set_ylabel('Residual Error')
    # Residuals plot formatting
    ax2.axhline(0, linestyle='--', color='k', linewidth=1.5)
    yLimits = np.abs(ax2.get_ylim())
    if yLimits[1] > 1:
        ax2.set_ylim([-1, 1])
    else:
        ax2.set_ylim([-yLimits[1], yLimits[1]])

    return ax1, ax2

def select_data(cell_type_analyze, param_table):
    stacked_filtered_table = pd.DataFrame()
    for column_name in cell_type_analyze:
        filtered_rows = param_table[column_name] == 1
        filtered_table = param_table[filtered_rows]
        stacked_filtered_table = pd.concat([stacked_filtered_table, filtered_table])
    return stacked_filtered_table

def data_split(data, ratio_holdout, id_split_option = 'Cell_id'):

    # Create training and validation sets
    if (id_split_option == 'Cell_id'):
        cellNums = np.unique(data['Cell_id'])
    else:
        cellNums = np.unique(data['Test_id'])

    # Consistent rng seed for reproducible test/train sets
    np.random.seed(680)  # This seed trains 660 gives okay results

    if (ratio_holdout == 0): # this setup will jsut show the training set fitting errors
        trainset = cellNums
        validationset = []
    elif (ratio_holdout == 1):
        trainset = []
        validationset = cellNums
    else:
        try:
            trainset, validationset = train_test_split(cellNums, test_size=ratio_holdout, random_state=680)
        except:
            print(f"Not enough data, has to do 50% splitting training and testing")
            trainset, validationset = train_test_split(cellNums, test_size=0.5, random_state=680)

    data_train = data[data['Cell_id'].isin(trainset)]
    data_validation = data[data['Cell_id'].isin(validationset)]

    Res = {}
    Res['data_train'] = data_train
    Res['data_validation'] = data_validation
    Res['id_train'] = trainset
    Res['id_validation'] = validationset

    return Res

def data_split_adv(df_meta, conditions):

    train_set = []
    test_set = []

    for idx1, Cell_type in enumerate(conditions["Cell_type"]["values"]):
        for idx2, Temperature in enumerate(conditions["Temperature"]["values"]):
                for idx3, SOCc in enumerate(conditions["SOC"]["values"]):
                    # print("you are here")
                    if (conditions["Cell_type"]["withhold_flg"][idx1] >= 0)& \
                       (conditions["Temperature"]["pos_flg"][idx2] >= 0)& \
                       (conditions["SOC"]["include_flg"][idx3] >= 0):
                        
                        df_sub = df_meta[(df_meta["Cell_type"] == Cell_type) & \
                                            (df_meta["Temperature"] == Temperature) & \
                                            (df_meta["SOC"] == SOCc)]
                        
                        cellNums = np.unique(df_sub["Cell_id"])
                        cellNums = [int(element) for element in cellNums]

                        if len(cellNums)==0:
                            print(" Cell_type " + Cell_type + " Temperature " + str(Temperature) + \
                                  " SOC " + str(SOCc) + " NOT FUNNDED")
                        else:
                            if (conditions["Cell_type"]["withhold_flg"][idx1] == 0):
                                train_set.extend(cellNums)
                            elif (conditions["Cell_type"]["withhold_flg"][idx1] == 1):
                                test_set.extend(cellNums)
                            else:
                                if (conditions["Temperature"]["pos_flg"][idx2] == 0): # position 0 is in training set
                                    train_set.extend(cellNums) 
                                elif (conditions["Temperature"]["pos_flg"][idx2] == 1): # position 1 is in testing set
                                    test_set.extend(cellNums)                                                            
                                else:
                                    train_id, test_id = train_test_split(cellNums, \
                                        test_size=conditions["Temperature"]["pos_flg"][idx2], random_state=680)
                                    train_set.extend(train_id)
                                    test_set.extend(test_id)

    return train_set, test_set


'''

def data_split_adv2(df_meta, conditions, test_essence_flg=1):
    train_set = []
    test_set = []

    for idx1, Cell_type in enumerate(conditions["Cell_type"]["values"]):
        for idx2, Age_condition in enumerate(conditions["Temperature-SOC"]["values"]):
            if (conditions["Cell_type"]["withhold_flg"][idx1] >= 0) & \
               (conditions["Temperature-SOC"]["pos_flg"][idx2] >= 0):
                
                # Filter the dataframe based on conditions
                df_sub = df_meta[(df_meta["Cell_type"] == Cell_type) & \
                                 (df_meta["Temperature"] == Age_condition[0]) & \
                                 (df_meta["SOC"] == Age_condition[1])]
                
                # Get unique Cell_id values (non-numerical)
                cell_ids = np.unique(df_sub["Cell_id"])
                
                # Filter for "essence" cells (assuming essence cells are identified by some condition)
                cell_ids_essence = cell_ids

                if len(cell_ids) == 0:
                    print(f"Cell_type {Cell_type}, Temperature {Age_condition[0]}, SOC {Age_condition[1]} NOT FOUND")
                else:
                    if conditions["Cell_type"]["withhold_flg"][idx1] == 0:
                        train_set.extend(cell_ids)
                    elif conditions["Cell_type"]["withhold_flg"][idx1] == 1:
                        if test_essence_flg:
                            test_set.extend(cell_ids_essence)
                        else:
                            test_set.extend(cell_ids)
                    else:
                        if conditions["Temperature-SOC"]["pos_flg"][idx2] == 0:  # Position 0 is in training set
                            train_set.extend(cell_ids)
                        elif conditions["Temperature-SOC"]["pos_flg"][idx2] == 1:  # Position 1 is in testing set
                            if test_essence_flg:
                                test_set.extend(cell_ids_essence)
                            else:
                                test_set.extend(cell_ids)
                        else:
                            if test_essence_flg:
                                train_id_essence, test_id_essence = train_test_split(
                                    cell_ids_essence, 
                                    test_size=conditions["Temperature-SOC"]["pos_flg"][idx2], 
                                    random_state=680
                                )
                                train_id = [cell_id for cell_id in cell_ids if cell_id not in test_id_essence]
                                train_set.extend(train_id)
                                test_set.extend(test_id_essence)
                            else:
                                train_id, test_id = train_test_split(
                                    cell_ids, 
                                    test_size=conditions["Temperature-SOC"]["pos_flg"][idx2], 
                                    random_state=680
                                )
                                train_set.extend(train_id)
                                test_set.extend(test_id)

    return train_set, test_set

'''
#Remove Augumented data


def data_split_adv2(df_meta, conditions, test_essence_flg=1):
    train_set = []
    test_set = []

    for idx1, Cell_type in enumerate(conditions["Cell_type"]["values"]):
        for idx2, Age_condition in enumerate(conditions["Temperature-SOC"]["values"]):
            if (conditions["Cell_type"]["withhold_flg"][idx1] >= 0) & \
               (conditions["Temperature-SOC"]["pos_flg"][idx2] >= 0):
                
                # Filter the dataframe based on conditions
                df_sub = df_meta[(df_meta["Cell_type"] == Cell_type) & \
                                 (df_meta["Temperature"] == Age_condition[0]) & \
                                 (df_meta["SOC"] == Age_condition[1])]
                
                # Get unique Cell_id values (non-numerical)
                cell_ids = np.unique(df_sub["Cell_id"])
                
                # Filter out augmented data (Cell_id containing underscores)
                cell_ids_raw = [cell_id for cell_id in cell_ids if "_" not in cell_id]
                cell_ids_augmented = [cell_id for cell_id in cell_ids if "_" in cell_id]

                if len(cell_ids_raw) == 0:
                    print(f"Cell_type {Cell_type}, Temperature {Age_condition[0]}, SOC {Age_condition[1]} NO RAW DATA FOUND")
                else:
                    if conditions["Cell_type"]["withhold_flg"][idx1] == 0:
                        # Add raw data to training set
                        train_set.extend(cell_ids_raw)
                        # Optionally, add augmented data to training set
                        train_set.extend(cell_ids_augmented)
                    elif conditions["Cell_type"]["withhold_flg"][idx1] == 1:
                        if test_essence_flg:
                            # Add only raw data to testing set
                            test_set.extend(cell_ids_raw)
                        else:
                            # Add raw and augmented data to testing set
                            test_set.extend(cell_ids_raw)
                            test_set.extend(cell_ids_augmented)
                    else:
                        if conditions["Temperature-SOC"]["pos_flg"][idx2] == 0:  # Position 0 is in training set
                            # Add raw data to training set
                            train_set.extend(cell_ids_raw)
                            # Optionally, add augmented data to training set
                            train_set.extend(cell_ids_augmented)
                        elif conditions["Temperature-SOC"]["pos_flg"][idx2] == 1:  # Position 1 is in testing set
                            if test_essence_flg:
                                # Add only raw data to testing set
                                test_set.extend(cell_ids_raw)
                            else:
                                # Add raw and augmented data to testing set
                                test_set.extend(cell_ids_raw)
                                test_set.extend(cell_ids_augmented)
                        else:
                            if test_essence_flg:
                                # Split raw data into train and test sets
                                train_id_essence, test_id_essence = train_test_split(
                                    cell_ids_raw, 
                                    test_size=conditions["Temperature-SOC"]["pos_flg"][idx2], 
                                    random_state=680
                                )
                                train_set.extend(train_id_essence)
                                test_set.extend(test_id_essence)
                                # Optionally, add augmented data to training set
                                train_set.extend(cell_ids_augmented)
                            else:
                                # Split raw and augmented data into train and test sets
                                train_id, test_id = train_test_split(
                                    cell_ids, 
                                    test_size=conditions["Temperature-SOC"]["pos_flg"][idx2], 
                                    random_state=680
                                )
                                train_set.extend(train_id)
                                test_set.extend(test_id)

    return train_set, test_set

def data_split_predetermined(df_meta, conditions, trainid_predeter, testid_predeter, test_essence_flg=1):
    train_set = []
    test_set = []

    for idx1, Cell_type in enumerate(conditions["Cell_type"]["values"]):
        for idx2, Age_condition in enumerate(conditions["Temperature-SOC"]["values"]):
            
            if (conditions["Cell_type"]["withhold_flg"][idx1] >= 0) and \
               (conditions["Temperature-SOC"]["pos_flg"][idx2] >= 0):
                
                df_sub = df_meta[(df_meta["Cell_type"] == Cell_type) &
                                 (df_meta["Temperature"] == Age_condition[0]) &
                                 (df_meta["SOC"] == Age_condition[1])]
                
                cellNums = df_sub["Cell_id"].unique().tolist()
                cellNums_essence = [cell for cell in cellNums if isinstance(cell, str) or (isinstance(cell, int) and 100000 <= cell <= 999999)]
                
                if not cellNums:
                    print(f"Cell_type {Cell_type} Temperature {Age_condition[0]} SOC {Age_condition[1]} NOT FOUND")
                else:
                    withhold_flag = conditions["Cell_type"]["withhold_flg"][idx1]
                    pos_flag = conditions["Temperature-SOC"]["pos_flg"][idx2]
                    
                    if withhold_flag == 0:
                        train_set.extend(cellNums)
                    elif withhold_flag == 1:
                        test_set.extend(cellNums_essence if test_essence_flg else cellNums)
                    else:
                        if pos_flag == 0:
                            train_set.extend(cellNums)
                        elif pos_flag == 1:
                            test_set.extend(cellNums_essence if test_essence_flg else cellNums)
                        else:
                            if test_essence_flg:
                                test_id_essence = list(set(cellNums_essence) & set(testid_predeter))
                                train_id = list(set(cellNums) & set(trainid_predeter))
                            else:
                                test_id = list(set(cellNums) & set(testid_predeter))
                                train_id = list(set(cellNums) & set(trainid_predeter))
                            
                            train_set.extend(train_id)
                            test_set.extend(test_id_essence if test_essence_flg else test_id)
    
    return train_set, test_set


def Run_MC(df_cal, full_pred_table_test, test_set, sigmoid_mdl_flg):

    if sigmoid_mdl_flg:
        # Given sigmoid model
        sigmoid_mdl = lambda x, *theta: 1 - 2 * theta[0] * (0.5 - (1 / (1 + np.exp((theta[1] * abs(x)) ** (theta[2])))))

        # Number of Monte Carlo simulations
        num_simulations = 100

        # Generate x values
        x_values = np.arange(0, 201, 1)

        # Perform Monte Carlo simulations
        for i in range(num_simulations):

            covariance_values = full_pred_table_test.iloc[0][3:]

            # Create a 3x3 covariance matrix with symmetric elements
            covariance_matrix = np.zeros((3, 3))
            covariance_matrix[0, 0] = covariance_values[0]  # theta_1_var
            covariance_matrix[1, 1] = covariance_values[1]  # theta_2_var
            covariance_matrix[2, 2] = covariance_values[2]  # theta_3_var
            covariance_matrix[0, 1] = covariance_matrix[1, 0] = covariance_values[3]  # theta_1_2_cov
            covariance_matrix[0, 2] = covariance_matrix[2, 0] = covariance_values[4]  # theta_1_3_cov
            covariance_matrix[1, 2] = covariance_matrix[2, 1] = covariance_values[5]  # theta_2_3_cov

            # Generate theta values from multivariate normal distribution
            theta = np.random.multivariate_normal(full_pred_table_test.iloc[0][0:3], covariance_matrix)    
            
            # Calculate y values using the sigmoid model
            y_values = sigmoid_mdl(x_values, *theta)
            
            # Plot the trajectory (make all simulated trajectories grey)
            plt.plot(x_values, y_values, color='grey', alpha=0.5, label='_nolegend_')
    else:
        # Given sigmoid model
        sigmoid_mdl = lambda x, *theta: 1 - 2 * theta[0] * (0.5 - (1 / (1 + np.exp((theta[1] * abs(x)) ** (theta[2])))))

        # Number of Monte Carlo simulations
        num_simulations = 100

        # Generate x values
        x_values = np.arange(0, 201, 1)

        # Perform Monte Carlo simulations
        for i in range(num_simulations):

            covariance_values = full_pred_table_test.iloc[0][3:]

            # Create a 3x3 covariance matrix with symmetric elements
            covariance_matrix = np.zeros((3, 3))
            covariance_matrix[0, 0] = covariance_values[0]  # theta_1_var
            covariance_matrix[1, 1] = covariance_values[1]  # theta_2_var
            covariance_matrix[2, 2] = covariance_values[2]  # theta_3_var
            covariance_matrix[0, 1] = covariance_matrix[1, 0] = covariance_values[3]  # theta_1_2_cov
            covariance_matrix[0, 2] = covariance_matrix[2, 0] = covariance_values[4]  # theta_1_3_cov
            covariance_matrix[1, 2] = covariance_matrix[2, 1] = covariance_values[5]  # theta_2_3_cov

            # Generate theta values from multivariate normal distribution
            theta = np.random.multivariate_normal(full_pred_table_test.iloc[0][0:3], covariance_matrix)    
            
            # Calculate y values using the sigmoid model
            y_values = sigmoid_mdl(x_values, *theta)
            
            # Plot the trajectory (make all simulated trajectories grey)
            plt.plot(x_values, y_values, color='grey', alpha=0.5, label='_nolegend_')

    # show the measured data
    df_sub = df_cal[df_cal["Test_id"] == test_set[0]]
    plt.scatter(df_sub["Calendar_DateTime(days)"], df_sub["q_dis_rel"], s=10, label="Measured Data",color = 'orange')

    # Add labels, title, and legend
    plt.xlabel('Calendar_DateTime(days)')
    plt.ylabel('Normalized Capacity')
    plt.title('Monte Carlo Simulation of Sigmoid Model')
    plt.legend()

    # Set x-axis limit
    plt.xlim(0, 200)

    # Show the plot
    plt.show()


def Run_MC_matversion(df_cal, theta_mean, theta_var, test_set):

    # Given sigmoid model
    sigmoid_mdl = lambda x, *theta: 1 - 2 * theta[0] * (0.5 - (1 / (1 + np.exp((theta[1] * abs(x)) ** (theta[2])))))

    # Number of Monte Carlo simulations
    num_simulations = 100

    # Generate x values
    x_values = np.arange(0, 201, 1)

    # Perform Monte Carlo simulations
    for i in range(num_simulations):

        # Generate theta values from multivariate normal distribution
        theta = np.random.multivariate_normal(theta_mean, theta_var)    
        
        # Calculate y values using the sigmoid model
        y_values = sigmoid_mdl(x_values, *theta)
        
        # Plot the trajectory (make all simulated trajectories grey)
        plt.plot(x_values, y_values, color='grey', alpha=0.5, label='_nolegend_')

    # show the measured data
    df_sub = df_cal[df_cal["Test_id"] == test_set[0]]
    plt.scatter(df_sub["Calendar_DateTime(days)"], df_sub["q_dis_rel"], s=10, label="Measured Data",color = 'orange')

    # Add labels, title, and legend
    plt.xlabel('Calendar_DateTime(days)')
    plt.ylabel('Normalized Capacity')
    plt.title('Monte Carlo Simulation of Sigmoid Model')
    plt.legend()

    # Set x-axis limit
    plt.xlim(0, 200)

    # Show the plot
    plt.show()


def prepare_features_response(target_set, data_dict_id, sigmoidal_model_flg, known_window_indx):
    # Initialize an empty list to store rows of data
    rows_to_concat = []
    output = []

    for cell_id in target_set:
    # for cell_id in list(set(target_set).intersection(set(data_dict_id.keys()))):
        # Extract data for the row
        #cell_type = data_dict_id[test_id]["Cell_type"]
        cell_id = str(cell_id)
        # try:
        Temperature = data_dict_id[cell_id]["agingconditions"][0]
        SOC = data_dict_id[cell_id]["agingconditions"][1]
        # except:
        # Temperature = data_dict_id[cell_id]["testpoint"][0]
        # SOC = data_dict_id[cell_id]["testpoint"][1]

        if known_window_indx != "NaN":
            theta_mean = np.array(data_dict_id[cell_id]['theta'][known_window_indx])
            # Create a row as a list
            row = [Temperature, SOC] + theta_mean.tolist()
        else:
            row = [Temperature, SOC]

        # Append the row to the list of rows
        rows_to_concat.append(row)

        # append the last theta (theta_3 for sigmoidal or theta_2 for powerlaw) as the output
        output.append(np.array(data_dict_id[cell_id]['theta'][1][-1]))

    if known_window_indx != "NaN":
        if sigmoidal_model_flg:
            # Create a DataFrame from the list of rows and specify column names
            column_names = ['Temperature', 'SOC', 'theta_1', 'theta_2', 'theta_3']
            features_table = pd.DataFrame(rows_to_concat, columns=column_names)
            response_table = pd.DataFrame(output, columns=["theta_3"])
        else:
            column_names = ['Temperature', 'SOC', 'theta_1', 'theta_2']
            features_table = pd.DataFrame(rows_to_concat, columns=column_names)
            response_table = pd.DataFrame(output, columns=["theta_2"])
    else:
        column_names = ['Temperature', 'SOC']
        features_table = pd.DataFrame(rows_to_concat, columns=column_names)
        response_table = pd.DataFrame(output, columns=["theta_2"])

    return features_table, response_table

def calculate_rmspe(response_actual, response_pred):
    rmspe = 100 * (np.sum(((np.array(response_actual) - response_pred) / np.array(response_actual))**2) / len(response_actual)) ** 0.5
    return rmspe



def data_augmentation(df, average_axis="y"):
    test_id_set = np.unique(df["Test_id"])
    weight_list = np.linspace(0.2, 0.8, num=4)  # Equivalent to MATLAB linspace
    augmented_dfs = []
    cell_id_suffix = 0

    plt.figure()
    for test_id in test_id_set:
        df_per_test = df[df["Test_id"] == test_id].copy()

        # **Skip augmentation for testing data**
        if "Data_Type" in df.columns and df[df["Test_id"] == test_id]["Data_Type"].iloc[0] == "test":
            augmented_dfs.append(df_per_test)
            continue  # Skip augmentation for test data

        #if "is_test" in df_per_test.columns and df_per_test["is_test"].iloc[0] == 1:
        #    augmented_dfs.append(df_per_test)
        #    continue  # Skip augmentation for test data

        cell_id_unique = np.unique(df_per_test["Cell_id"])
        cell_id_pairs = list(combinations(cell_id_unique, 2))  # Generate unique pairs
        
        for pair in cell_id_pairs:
            for weight in weight_list:
                cell_id_suffix += 1
                if average_axis == "x":
                    averaged_df = average_seqs_timewise(
                        df[df["Cell_id"] == pair[0]],
                        df[df["Cell_id"] == pair[1]],
                        weight, cell_id_suffix
                    )
                else:
                    averaged_df = average_seqs_sohwise(
                        df[df["Cell_id"] == pair[0]],
                        df[df["Cell_id"] == pair[1]],
                        weight, cell_id_suffix
                    )
                
                plt.plot(averaged_df["Calendar_DateTime(days)"].to_numpy(), averaged_df["q_dis_rel"].to_numpy())

                # Append only for training data
                df_per_test = pd.concat([df_per_test, averaged_df], ignore_index=True)

        augmented_dfs.append(df_per_test)

    plt.show()
    augmented_df = pd.concat(augmented_dfs, ignore_index=True)
    return augmented_df

def average_seqs_timewise(df1, df2, weight, cell_id_suffix):
    # Create a new DataFrame to store the averaged sequence
    df_new = pd.DataFrame()

    # Calculate unique time points from both input DataFrames
    time = np.unique(np.concatenate((df1["Calendar_DateTime(days)"], df2["Calendar_DateTime(days)"])))

    # Determine the time scope for interpolation
    time_scope = min(df1["Calendar_DateTime(days)"].iloc[-1], df2["Calendar_DateTime(days)"].iloc[-1])
    time = time[time <= time_scope]

    # Interpolate sequences for both dataframes
    seq1 = np.interp(time, df1["Calendar_DateTime(days)"], df1["q_dis_rel"])
    seq2 = np.interp(time, df2["Calendar_DateTime(days)"], df2["q_dis_rel"])

    # Populate the new DataFrame with interpolated values and time
    df_new["Calendar_DateTime(days)"] = time
    df_new["q_dis_rel"] = seq1 * weight + seq2 * (1 - weight)

    # Copy other columns from df1
    columns_to_keep = ["Calendar_DateTime(days)", "q_dis_rel"]
    columns_to_copy = ["Cell_type","Cell_chemistry", "Form_factor",\
                       "Temperature", "SOC", "Test_id", "Cell_id"]

    columns_to_nan = [col for col in df1.columns if col not in \
                      columns_to_keep + columns_to_copy]
    
    for col in columns_to_copy:
        df_new[col] = df1[col].iloc[0]
    
    df_new["Cell_id"] = [int(str(item) + str(cell_id_suffix)) for item in df_new["Cell_id"]]

    for col in columns_to_nan:
        df_new[col] = np.nan

    return df_new

def average_seqs_sohwise(df1, df2, weight, cell_id_suffix):
    # Create a new DataFrame to store the averaged sequence
    df_new = pd.DataFrame()

    # Ensure "q_dis_rel" exists in both DataFrames
    if "q_dis_rel" not in df1.columns or "q_dis_rel" not in df2.columns:
        raise ValueError("Missing 'q_dis_rel' column in input DataFrames.")

    # Calculate unique time points from both input DataFrames
    q = np.unique(np.concatenate((df1["q_dis_rel"], df2["q_dis_rel"])))

    # Determine the time scope for interpolation
    q_min = max(df1["q_dis_rel"].iloc[-1], df2["q_dis_rel"].iloc[-1])
    q = q[q >= q_min]

    # Interpolate sequences for both dataframes
    seq1 = np.interp(q, df1["q_dis_rel"].iloc[::-1], df1["Calendar_DateTime(days)"].iloc[::-1])
    seq2 = np.interp(q, df2["q_dis_rel"].iloc[::-1], df2["Calendar_DateTime(days)"].iloc[::-1])

    # Populate the new DataFrame with interpolated values and time
    df_new["q_dis_rel"] = q[::-1]
    inverse_calendar_week = seq1 * weight + seq2 * (1 - weight)
    df_new["Calendar_DateTime(days)"] = inverse_calendar_week[::-1]

    # Columns to keep and copy
    columns_to_keep = ["Calendar_DateTime(days)", "q_dis_rel"]
    columns_to_copy = ["Cell_type", "Cell_chemistry", "Form_factor",
                       "Temperature", "SOC", "Test_id", "Cell_id"]

    columns_to_nan = [col for col in df1.columns if col not in columns_to_keep + columns_to_copy]

    # Copy metadata columns from df1
    for col in columns_to_copy:
        if col in df1.columns:
            df_new[col] = df1[col].iloc[0]

    # Ensure 'Cell_id' remains a string and avoids conversion errors
    df_new["Cell_id"] = [str(item) + "_" + str(cell_id_suffix) for item in df_new["Cell_id"]]

    # Assign NaN to other columns
    for col in columns_to_nan:
        df_new[col] = np.nan

    return df_new

import pandas as pd
import time
import numpy as np

def avg_repeat_exp(root_folder, fileidtocheck, repeat_times = 1, train_or_test = "test"):

    def read_df_from_file(file_path):
        with open(file_path, "r") as filename:
            return pd.read_json(filename, lines=True)

    def extract_cell_types(df):
        for i in range(df.shape[0]):
            df.at[i, "cell_type_undertest"] = df.at[i, "cell_type_undertest"][0]
        return np.unique(df["cell_type_undertest"])
    
    file_path_template = f"{root_folder}/df_res_{fileidtocheck}_rep_{{}}.json"

    # Read the initial DataFrame
    df_res = read_df_from_file(file_path_template.format(0))
    cell_type_undertest = extract_cell_types(df_res)

    # Initialize a list to store DataFrames
    dfs_list = [pd.DataFrame() for _ in range(repeat_times)]
    timestamp = int(time.time())

    for repeat_indx in range(repeat_times):
        df_res = read_df_from_file(file_path_template.format(repeat_indx))
        cell_type_undertest = extract_cell_types(df_res)
        print(cell_type_undertest)
        df_cal = pd.DataFrame()
        for cell_type in cell_type_undertest:
            type_mask = df_res["cell_type_undertest"] == cell_type
            df_res_f = df_res[type_mask].reset_index(drop=True)
            if train_or_test == "test":
                file2testlist = df_res_f.iloc[-1]["filename_test"]
            else:
                file2testlist = df_res_f.iloc[-1]["filename_train"]
            # print(str(repeat_indx) + "_Test set Investigation")
            # print(df_res_f.iloc[-1]["test_set"])

            for fileloc in file2testlist:
                df_temp = read_df_from_file(fileloc)
                # Find the index where the condition is satisfied
                print(np.unique(df_temp["Cell_id"]))
                print(str(repeat_indx) + "_")
                print(df_temp.shape[0])
                # index = df_temp[np.max(df_temp["Calendar_Time(weeks)_pred"]) < df_temp["Calendar_Time(weeks)"]].index
                # # Update values in the "q_dis_rel_pred" column with "NaN"
                # df_temp.loc[index, "q_dis_rel_pred"] = np.nan

                #df_cal = df_cal.append(df_temp, ignore_index=True)
                df_cal = pd.concat([df_cal,df_temp], ignore_index=True)

        dfs_list[repeat_indx] = df_cal

    sum_df = pd.DataFrame()
    numeric_columns_df = dfs_list[0].select_dtypes(include=[np.number])
    sum_df = numeric_columns_df
    
    if len(dfs_list)>1:
        for df in dfs_list[1:]:
            numeric_columns_df = df.select_dtypes(include=[np.number])
            sum_df = sum_df.add(numeric_columns_df)

    average_df = sum_df / len(dfs_list)
    average_df = pd.concat([average_df, dfs_list[0].drop(columns=sum_df.columns)], axis=1)

    timestamp = int(time.time())
    file_name_store = f"Results/df_cal_lstm_{timestamp}.json"
    
    with open(file_name_store , "w") as filename:
        average_df.to_json(filename, orient='records', lines=True)
    
    return file_name_store

def avg_repeat_exp_temp_task(root_folder, fileidtocheck, repeat_times = 1, train_or_test = "test"):
    def read_df_from_file(file_path):
        with open(file_path, "r") as filename:
            return pd.read_json(filename, lines=True)

    def extract_temp_types(df):
        for i in range(df.shape[0]):
            df.at[i, "temp_undertest"] = df.at[i, "temp_undertest"][0]
        return np.unique(df["temp_undertest"])
    
    file_path_template = f"{root_folder}/df_res_{fileidtocheck}_rep_{{}}.json"

    # Read the initial DataFrame
    df_res = read_df_from_file(file_path_template.format(0))
    temp_undertest = extract_temp_types(df_res)

    # Initialize a list to store DataFrames
    dfs_list = [pd.DataFrame() for _ in range(repeat_times)]
    timestamp = int(time.time())

    for repeat_indx in range(repeat_times):
        df_res = read_df_from_file(file_path_template.format(repeat_indx))
        temp_undertest = extract_temp_types(df_res)
        print(temp_undertest)
        df_cal = pd.DataFrame()
        for temp_type in temp_undertest:
            type_mask = df_res["temp_undertest"] == temp_type
            df_res_f = df_res[type_mask].reset_index(drop=True)
            if train_or_test == "test":
                file2testlist = df_res_f.iloc[-1]["filename_test"]
                print("----------------")
            else:
                file2testlist = df_res_f.iloc[-1]["filename_train"]
            # print(str(repeat_indx) + "_Test set Investigation")
            # print(df_res_f.iloc[-1]["test_set"])

            for fileloc in file2testlist:
                df_temp = read_df_from_file(fileloc)
                # Find the index where the condition is satisfied
                print(np.unique(df_temp["Cell_id"]))
                print(str(repeat_indx) + "_")
                print(df_temp.shape[0])
                # index = df_temp[np.max(df_temp["Calendar_DateTime(days)_pred"]) < df_temp["Calendar_DateTime(days)"]].index
                # # Update values in the "q_dis_rel_pred" column with "NaN"
                # df_temp.loc[index, "q_dis_rel_pred"] = np.nan

                df_cal = df_cal.append(df_temp, ignore_index=True)

        dfs_list[repeat_indx] = df_cal

    sum_df = pd.DataFrame()
    numeric_columns_df = dfs_list[0].select_dtypes(include=[np.number])
    sum_df = numeric_columns_df
    
    if len(dfs_list)>1:
        for df in dfs_list[1:]:
            numeric_columns_df = df.select_dtypes(include=[np.number])
            sum_df = sum_df.add(numeric_columns_df)

    average_df = sum_df / len(dfs_list)
    average_df = pd.concat([average_df, dfs_list[0].drop(columns=sum_df.columns)], axis=1)

    timestamp = int(time.time())
    print("....................")
    with open(f"Results/df_cal_lstm_{timestamp}.json", "w") as filename:
        average_df.to_json(filename, orient='records', lines=True)

def single_repeat_exp(root_folder, fileidtocheck, repeat_indx = 0, train_or_test = "test"):

    def read_df_from_file(file_path):
        with open(file_path, "r") as filename:
            return pd.read_json(filename, lines=True)

    def extract_temp_types(df):
        for i in range(df.shape[0]):
            df.at[i, "temp_undertest"] = df.at[i, "temp_undertest"][0]
        return np.unique(df["temp_undertest"])
    
    file_path_template = f"{root_folder}/df_res_{fileidtocheck}_rep_{repeat_indx}.json"

    # Read the initial DataFrame
    df_res = read_df_from_file(file_path_template.format(0))
    cell_type_undertest = extract_temp_types(df_res)

    # Initialize a list to store DataFrames 
    timestamp = int(time.time())

    df_res = read_df_from_file(file_path_template.format(repeat_indx))
    cell_type_undertest = extract_temp_types(df_res)
    print(cell_type_undertest)
    df_cal = pd.DataFrame()

    for cell_type in cell_type_undertest:
        type_mask = df_res["cell_type_undertest"] == cell_type
        df_res_f = df_res[type_mask].reset_index(drop=True)
        if train_or_test == "test":
            file2testlist = df_res_f.iloc[-1]["filename_test"]
        else:
            file2testlist = df_res_f.iloc[-1]["filename_train"]

        for fileloc in file2testlist:
            df_temp = read_df_from_file(fileloc)
            df_cal = df_cal.append(df_temp, ignore_index=True)
            print(df_cal)

    timestamp = int(time.time())
    with open(f"Results/df_cal_lstm_{timestamp}.json", "w") as filename:
        df_cal.to_json(filename, orient='records', lines=True)

def single_repeat_exp_temp_task(root_folder, fileidtocheck, repeat_indx = 0, train_or_test = "test"):

    def read_df_from_file(file_path):
        with open(file_path, "r") as filename:
            return pd.read_json(filename, lines=True)

    def extract_temp_types(df):
        for i in range(df.shape[0]):
            df.at[i, "temp_undertest"] = df.at[i, "temp_undertest"][0]
        return np.unique(df["temp_undertest"])
    
    file_path_template = f"{root_folder}/df_res_{fileidtocheck}_rep_{repeat_indx}.json"

    # Read the initial DataFrame
    df_res = read_df_from_file(file_path_template.format(0))
    temp_undertest = extract_temp_types(df_res)

    # Initialize a list to store DataFrames
    timestamp = int(time.time())

    df_res = read_df_from_file(file_path_template.format(repeat_indx))
    temp_undertest = extract_temp_types(df_res)
    print(temp_undertest)
    df_cal = pd.DataFrame()

    for cell_type in temp_undertest:
        type_mask = df_res["temp_undertest"] == cell_type
        df_res_f = df_res[type_mask].reset_index(drop=True)
        if train_or_test == "test":
            file2testlist = df_res_f.iloc[-1]["filename_test"]
        else:
            file2testlist = df_res_f.iloc[-1]["filename_train"]

        for fileloc in file2testlist:
            df_temp = read_df_from_file(fileloc)
            df_cal = df_cal.append(df_temp, ignore_index=True)
            print(df_cal)

    timestamp = int(time.time())
    with open(f"Results/df_cal_lstm_{timestamp}.json", "w") as filename:
        df_cal.to_json(filename, orient='records', lines=True)


