import numpy as np
import pandas as pd
import json
import os
from tqdm import tqdm
from .Raw_data_builder import load_raw_obj
from datetime import datetime
import re



def generate_sum_data(cell_type, raw_path, save_path, code_path, overwrite=True):
    """
    This function looks through the raw data folder provided with raw_path and generates the feature 
    dataframe for all of the raw data that is in that folder. This function should call feature functions
    that are general enough that it doesn't arbitrarily fail on several otherwise good files. 
    
    Args:
    @cell_type(str): String of what cell type it is (ex: "Panasonic NCR18650B")
    @raw_path(str): Path to the raw data json objects
    @save_path(str): Path of where to save the summary data objects
    @code_path(string): Where the ICWERX_cells.csv is stored. This is also where the sum and raw code is. 
    @overwrite(Boolean): Whether you want to overwrite already existing summary objects
    """
    
    icwerx_cell_id_path = code_path+"ICWERX_cells.csv"
    cell_id_df = pd.read_csv(icwerx_cell_id_path, dtype=str, index_col=False)
    cell_type_df = cell_id_df[cell_id_df["Cell_type"]==cell_type]
    cell_id_list = list(cell_type_df["Cell_id"])
    files_failed = []
    
    for i in tqdm(range(len(cell_id_list[:]))):
        cell_id=str(cell_id_list[i])

        try:
            sum_obj = generate_sum_data_cell_id(cell_id, raw_path)
            filename = save_path+"{}_sum.json".format(cell_id)
            sum_obj.to_json_file(filename, overwrite=overwrite)
        except:
            files_failed.append(cell_id)

    return files_failed

def generate_sum_data_cell_id(cell_id, raw_path):
    """
    This function generates a cellLife_sum_obj for a specific cell_id. It uses
    the raw data that is already generated (and given via the raw_path) to perform
    featurization scripts to get metrics of interest.
    
    Args:
    @cell_id(str): Unqiue Cell identification number ex: "410604"
    @raw_path(str): Path to where all the raw data objects are stored
    
    Returns:
    @sum_obj(cellLife_sum_obj): Summary data object for that cell_id
    """
    
    file_name = [x for x in os.listdir(raw_path) if x.startswith(cell_id)][0]
    file_path = raw_path+file_name
    
    raw_obj = load_raw_obj(file_path)
    total_df = raw_obj.raw_data

    total_num_diags = total_df["diag_num"].iloc[-1]+1

    df_featurized = pd.DataFrame()

    for i in range(total_num_diags):

        df_diag = total_df[total_df["diag_num"]==i]
        #If diagnostic failed don't try to generate features
        if diagnostic_failed(df_diag):
            continue
        
        #get header for corresponding diagnostic
        time_folder_names = list(raw_obj.meta_data.keys())
        time_folder_names.sort(key=lambda x: int(x[1:]))
        header = raw_obj.meta_data[time_folder_names[i]]

        temp_feat_total_df = generate_diag_summary_dataframe(df_diag, header)
        #Concatenate to total df
        df_featurized = pd.concat([df_featurized, temp_feat_total_df], ignore_index=True)

    #add a column for the date_time measure in days
    if len(df_featurized)>0:
        start_date = datetime.strptime(df_featurized["Calendar_Time(date)"].iloc[0], '%Y-%m-%d')
        df_featurized["Calendar_DateTime(days)"] = df_featurized["Calendar_Time(date)"].apply(lambda x: (datetime.strptime(x, '%Y-%m-%d')-start_date).days)


    #save to sum object
    sum_obj = cellLife_sum_obj(meta_data=raw_obj.meta_data, summary_data=df_featurized, 
                               comment=raw_obj.comment)
    return sum_obj

def generate_diag_summary_dataframe(df_diag, header):
    """
    This is a wrapper function that contains all the summary dataframes that are to
    be generated on a single, specific diagnostic cycle. These dataframes are then 
    concatenated and returned. Header is used to get the actual date that the data
    was collected instead of relying on the folder naming structure for the dates.
    
    Args:
    @df_diag(pd.DataFrame): Dataframe of a single diagnostic on a single cell worth of data
    @header(str): String of the header present in the raw data.
    
    Returns:
    @temp_feat_total_df(pd.DataFrame): Dataframe with all the features concatenated as columns.
            This dataframe essentially has a single row with many columns for different features
    """
    temp_feat_df_time   = pd.DataFrame({"Calendar_Time(weeks)": [df_diag["Calendar_Time(weeks)"].iloc[0]], 
                                     "diag_num": [df_diag["diag_num"].iloc[0]],
                                     "Calendar_Time(date)": get_testing_date(header)})
    temp_feat_df_cap    = generate_capacity_df(df_diag)
    temp_feat_df_energy = generate_energy_df(df_diag)
    temp_feat_df_res    = generate_high_soc_res_df(df_diag)
    temp_feat_total_df  = pd.concat([temp_feat_df_cap, temp_feat_df_energy, 
                                     temp_feat_df_res, temp_feat_df_time], axis=1)
    return temp_feat_total_df

def diagnostic_failed(df_diag):
    """
    This function determines if a diagnostic has failed. If so then it does not attempt to gather
    any features on the data
    Args:
    @df_diag(pd.DataFrame): DataFrame with data from a single diagnostic cycle of a single cell
    
    Returns: Boolean, True when the diagnostic has failed, False if it has not
    
    """
    cycle_list = sorted(set(df_diag["Cycle"]))
    
    #Arbitrary number here, but if it is less than 7 it didn't complete
    return (len(cycle_list) < 7)    

def load_sum_obj(file_path):
    """
    This function converts the json file back in to a cellLife_data_object and returns it. Manually add each field 
    and convert certain json fields back in to pandas dataframes
    
    Args:
    @file_path(string): location to the file of interest
    
    Returns:
    @obj(cellLife_data_object): reconstructed cellLife_sum_obj
    """
    
    with open(file_path, 'r') as openfile:
         json_file = json.load(openfile)
            
    
    meta_data = json_file["meta_data"]
    summary_data = pd.read_json(json_file["summary_data"])
    comment = json_file["comment"]
    obj = cellLife_sum_obj(meta_data=meta_data, summary_data=summary_data, comment=comment)
    return obj

class cellLife_sum_obj():
    def __init__(self, meta_data, summary_data, comment="N/A"):
        """
        Constructor for cellLife_data_object
        Args:
        @meta_data(Dict): Dictionary with key being the week, value is all the header files
        @summary_data(pd.DataFrame): concatentation of all raw data with the inclusion of 
            Calendar time column
        @comment(string): A string commenting on the data. For example: week 13 has a mistake. 
        """
        self.meta_data     = meta_data
        self.summary_data  = summary_data
        self.comment       = comment
        
    def to_json_file(self, file_path, overwrite=False):
        """
        This function saves the cellLife_data_object to a json file. All pieces are converted to 
        serializable objects such as Pandas dataframes to json and then put inside a parent
        dictionary which is converted to the json file.

        Args:
        @file_path(string): Path to save_file location
        @overwrite(Boolean): True if you want to overwrite the file at file_path

        Returns:
        None
        """
        
        #throw error if file already exists so we don't overwrite it
        if (os.path.exists(file_path) and not overwrite):
            raise Exception("File already exists")
        #If file exists, but you want to overwrite it delete it first
        if (os.path.exists(file_path) and overwrite):
            os.remove(file_path)
        #This essentially does what an encoder does
        dict_to_save = {"meta_data":self.meta_data, "summary_data":self.summary_data.to_json(),
                       "comment": self.comment}
        #Open and save to json file
        with open(file_path, "w") as outfile:
            json.dump(dict_to_save, outfile)
    
def get_testing_date(header):
    """
    Given a header string this will try to determine the testing date. Within the header
    must be a string of characters that looks like "Date of Test: 11 January 2023". This also
    supports headers in an alternate format specifically where the date of test is reported
    as "Started 10/7/2013" must be in format m/d/YYYY.

    Args:
    header(str): Header present in the raw data file

    Returns: Date in the format yyyy-mm-dd

    """

    #The date should be after this
    date_identifier = "Date of Test:" 
    date_identifier_alt = "Started"


    #This gives syntax for what to search for in the date after
    #First number should be or 2 numbers long
    #Second should be a full month name (i.e. not Jan)
    #Third should be a 4 number year i.e. 2023 not 23
    #should be separated by spaces
    date_pattern = r'\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}'
    
    match = re.search(date_identifier, header, re.IGNORECASE)
    #must be format 9/7/2012 or 12/13/2014. Year must be 4 digits
    date_pattern_alt = r'\d{1,2}/\d{1,2}/\d{4}'
    match_alt = re.search(date_identifier_alt, header, re.IGNORECASE)


    if match:
        date_match = re.search(date_pattern, header[match.end():])
        extracted_date = datetime.strptime(date_match.group(), '%d %B %Y').date()

        if date_match:
            return str(extracted_date)
        else:
            raise Exception("Date not in required format")
    #Alt match found (different header format)
    elif match_alt:
        date_match = re.search(date_pattern_alt, header[match_alt.end():])
        extracted_date = datetime.strptime(date_match.group(), '%m/%d/%Y').date()

        if date_match:
            return str(extracted_date)
        else:
            raise Exception("Date not in required format")

    else:
        raise Exception("Date Identifier not found")

def get_capacity(df_cycle, state="D", no_CV = True):
    """
    Input the cycle of interest and this will provide the capacity. If the no_CV flag is is True
    it will return only the CC capacity of the charge capacity. The CV is determined by the current
    falling 1/100th below its average value. The discharge capacity doesn't have a CV hold, so nothing
    changes for this
    
    Args:
    @df_cycle(pd.DataFrame): A pandas dataframe filtered to be the RPT cycle of interest
    @state(string): Expects either "D" for discharge or "C" for charge
    
    Output:
    @capacity(float): Capacity of this cycle
    """
    
    #The charge state includes a CV hold. This might not want to be included.
    if ((state=="C") & no_CV):
        #Get CC current by just averaging what the current is for first few datapoints 
        avgCurr = np.mean(df_cycle["Current (A)"].iloc[:10])
        #If current falls below the average value by 1/100th of the value
        #You are in CV portion, this value needs to higher than noise
        epsilon=avgCurr/100
        temp_df = df_cycle[df_cycle["MD"]==state]
        temp_df = temp_df[temp_df["Current (A)"]>=avgCurr-epsilon]
        capacity = temp_df['Capacity (Ah)'].iloc[-1]
    #For discharge or if we also want the CV for charge
    else:
        capacity = df_cycle[df_cycle["MD"]==state]["Capacity (Ah)"].iloc[-1]

    return capacity

def get_energy(df_cycle, state="D", no_CV = True):
    """
    Input the cycle of interest and this will provide the capacity. If the no_CV flag is is True
    it will return only the CC capacity of the charge capacity. The discharge capacity doesn't have
    a CV hold, so nothing changes for this
    
    Args:
    @df_cycle(pd.DataFrame): A pandas dataframe filtered to be the RPT cycle of interest
    @state(string): Expects either "D" for discharge or "C" for charge
    
    Output:
    @capacity(float): Capacity of this cycle
    """
    
    #The charge state includes a CV hold. This might not want to be included.
    if ((state=="C") & no_CV):
        #Get CC current by just averaging what the current is for first few datapoints 
        avgCurr = np.mean(df_cycle["Current (A)"].iloc[:10])
        #If current falls below this average value by epsilon amount. You are in CV portion
        epsilon=avgCurr/100
        temp_df = df_cycle[df_cycle["MD"]==state]
        temp_df = temp_df[temp_df["Current (A)"]>=avgCurr-epsilon]
        energy = temp_df['Energy (Wh)'].iloc[-1]
    #For discharge or if we also want the CV for charge
    else:
        energy = df_cycle[df_cycle["MD"]==state]["Energy (Wh)"].iloc[-1]

    return energy

def get_high_SOC_resistance(df_cycle):
    """
    Gets the DCIR resistance after the rest at the top of charge. Relies on assumption 
    that 2nd and 3rd steps in the cycle contain the desired rest and discharge. Current
    is taken as the first current value upon discharge
    
    Inputs:
    @df_cycle(pd.DataFrame): A dataframe with just one cycle of interest within it
    
    Output(float): The value of DC resistance in mOhm
    """
    
    #The second and third steps contain the rest and discharge
    steps = sorted(set(df_cycle["Step"]))[1:3]
    temp_df = df_cycle[df_cycle["Step"].isin(steps)]

    rest_voltage = temp_df[temp_df["MD"]=="R"]["Voltage (V)"].iloc[-1]
    dis_voltage = temp_df[temp_df["MD"]=="D"]["Voltage (V)"].iloc[0]
    current = temp_df[temp_df["MD"]=="D"]["Current (A)"].iloc[0]

    return np.abs((dis_voltage-rest_voltage)/current)*1000

def generate_energy_df(df_diag):
    """
    This is a wrapper function for the dataframe to generate all the energy values of interest.
    Note that the naming convention relies on cycles 1-3 being a RPT_C/5 and cycles 4-6 being a
    RPT_1C. Note that the cycle number can be different, but the cycles order should be right.
    
    Inputs: pd.DataFrame for a single diagnostic. 
    
    Output: pd.DataFrame with columns corresponding to all energies of interest
    """
    
    df = pd.DataFrame()
    
    for idx, cycle in enumerate(range(1,7)):
        cycle_list = sorted(set(df_diag["Cycle"]))
        if cycle<4:
            for state in ["C", "D"]:
                name = "RPT0.2C_{}_{}_energy".format(idx,state)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_energy(df_cycle, state=state)]
                #If in charge state also get the charge energy with CV
                if state=="C":
                    name = "RPT0.2C_{}_{}_CV_energy".format(idx,state)
                    df[name]=[get_energy(df_cycle, state=state, no_CV = False)]
        #1C cycles
        else:
            for state in ["C", "D"]:
                name = "RPT1C_{}_{}_energy".format(idx-3, state)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_energy(df_cycle, state=state)]
                #If in charge state also get the charge energy with CV
                if state=="C":
                    name = "RPT1C_{}_{}_CV_energy".format(idx,state)
                    df[name]=[get_energy(df_cycle, state=state, no_CV = False)]


    return df

def generate_capacity_df(df_diag):
    """
    This is a wrapper function for the dataframe to generate all the capacity values of interest.
    Note that the naming convention relies on cycles 1-3 being a RPT_C/5 and cycles 4-6 being a
    RPT_1C. Note that the cycle number can be different, but the cycles order should be right.
    
    Inputs: pd.DataFrame for a single diagnostic. 
    
    Output: pd.DataFrame with columns corresponding to all capacities of interest
    """
    
    df = pd.DataFrame()
    
    for idx, cycle in enumerate(range(1,7)):
        cycle_list = sorted(set(df_diag["Cycle"]))
        if cycle<4:
            for state in ["C", "D"]:
                name = "RPT0.2C_{}_{}_capacity".format(idx,state)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_capacity(df_cycle, state=state)]
                #If in charge state also get the charge capacity with CV
                if state=="C":
                    name = "RPT0.2C_{}_{}_CV_capacity".format(idx,state)
                    df[name]=[get_capacity(df_cycle, state=state, no_CV = False)]

        #1C cycles
        else:
            for state in ["C", "D"]:
                name = "RPT1C_{}_{}_capacity".format(idx-3, state)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_capacity(df_cycle, state=state)]
                #If in charge state also get the charge capacity with CV
                if state=="C":
                    name = "RPT1C_{}_{}_CV_capacity".format(idx,state)
                    df[name]=[get_capacity(df_cycle, state=state, no_CV = False)]
    return df

def generate_high_soc_res_df(df_diag):
    """
    This is a wrapper function for the dataframe to generate all the high soc resistance values of interest.
    Note that the naming convention relies on cycles 1-3 being a RPT_C/5 and cycles 4-6 being a
    RPT_1C. Note that the cycle number can be different, but the cycles order should be right.
    
    Inputs: pd.DataFrame for a single diagnostic. 
    
    Output: pd.DataFrame with columns corresponding to all capacities of interest
    """
    
    df = pd.DataFrame()
    
    for idx, cycle in enumerate(range(1,7)):
        cycle_list = sorted(set(df_diag["Cycle"]))
        if cycle<4:
            for state in ["C", "D"]:
                name = "Res_100%_RPT0.2C_{}".format(idx)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_high_SOC_resistance(df_cycle)]
        #1C cycles
        else:
            for state in ["C", "D"]:
                name = "Res_100%_RPT1C_{}".format(idx-3)
                df_cycle = df_diag[df_diag["Cycle"]==cycle_list[cycle]]
                df[name]=[get_high_SOC_resistance(df_cycle)]

    return df

