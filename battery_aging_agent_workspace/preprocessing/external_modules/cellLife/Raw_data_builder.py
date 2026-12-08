import pandas as pd
import numpy as np
import os
import json
from tqdm import tqdm

def generate_raw_data(cell_type, overwrite=True, data_path="/Users/viveklam/Documents/MaccorData/", save_path="raw/"):
    """
    This function is meant to generate the raw data objects from the multiple folders 
    where the datafiles are stored currently. This function will essentially read all 
    the datafiles for different weeks/months, concatenate it all together in to a larger
    pd.DataFrame, and save this along with other metadata in a json file. The metadata 
    will be the header of each datafile. Extra columns are included for the calendar time
    approximated based on the week/month folder number ("Calendar_Time(weeks)"), and how 
    many diagnostics have occured (diag_num). 
    
    Args:
    @cell_type(string): The name of the cells you wish to load in. This should be the same name
                        as what is in the ICWERX csv, and the name of the folder where the data is
                        held
    @overwrite(boolean): Boolean whether the raw data should be overwritten or not
    @data_path(string): This is where the ICWERX provided cell data is stored 
    @save_path(string): Where to save the raw data
    """
    
    cell_id_df = pd.read_csv("ICWERX_cells.csv", dtype=str)
    cell_type_df = cell_id_df[cell_id_df["Cell_type"]==cell_type]
    parent_path = data_path+cell_type+"/"
    test_id_list = sorted(set(cell_type_df["Test_id"]))


    for i in tqdm(range(len(test_id_list[:])), leave=True):
        test_id = test_id_list[i]

        test_folder = [x for x in os.listdir(parent_path) if x.startswith(test_id)][0]
        test_path = parent_path+test_folder+"/"

        cell_id_list = list(cell_type_df[cell_type_df["Test_id"]==test_id]["Cell_id"])
        for j in range(len(cell_id_list)):
            cell_id = str(cell_id_list[j])
            obj = generate_raw_data_cell_id(cell_id, test_path)
            
            #save the obj
            filename = save_path+"{}_raw.json".format(cell_id)
            obj.to_json_file(filename, overwrite=overwrite)
    return None

def generate_raw_data_cell_id(cell_id, test_path):
    """
    This function will generate a cellLife_raw_obj. Given the cell_id and the test_path where it is located
    
    Args:
    @cell_id(str)  : Cell id string ex: "410604"
    @test_path(str): Location where of where the testing data can be found ex: 
                    "/Users/viveklam/Documents/MaccorData/Panasonic NCR18650GA/14394C14 (60 ųC @ 50% SoC)"
    
    Returns: cellLife_raw_obj with headers as the meta data and a total_df concatenated across all weeks
    """
    
    #In this case we will just delete the files that aren't relevant in the folder
    #So that timeNames can just be os.listdir() and not need to filter based on length
    timeNames = os.listdir(test_path)
    timeFolders = sorted(timeNames)
    #Filter out only names that start with W or M. Sometimes hidden files like ".DS_store" get included.
    timeFolders = [x for x in timeFolders if (x.startswith("W") or x.startswith("M"))]
    #First character is always a M or W. The next number indicates how long
    times = np.array([int(x[1:]) for x in timeFolders])
    #If it is a month folder. Approximate one month as 4 weeks and track that instead
    if timeFolders[0][0]=="M":
        times = times*4
    
    header_dict = {}
    total_df = pd.DataFrame()
    diag_num_counter = 0

    for t, tname in enumerate(timeFolders):
        week_path = test_path+tname+"/"

        file_name_temp = [x for x in os.listdir(week_path) if x.startswith(cell_id)]

        #If file has completed simply skip this loop
        if len(file_name_temp)==0:
            continue

        #Assign to file_name to get full file_path
        file_name = file_name_temp[0]
        file_path = week_path+file_name
        
        df, header_dict[tname] = read_data_file(file_path, encoding="iso-8859-1")
        df = standardize_raw_dataframe(df, times[t], diag_num_counter)
        diag_num_counter+=1

        #Add to the total dataframe
        total_df = pd.concat([total_df, df], ignore_index=True)
        
    #Build the raw data object
    obj = cellLife_raw_obj(meta_data=header_dict, raw_data=total_df)
    
    return obj

def standardize_raw_dataframe(df, time, diag_num):
    """
    This function contains all the code that is used to standardize column names,
    add extra columns, and remove nan rows.
    
    Args:
    @df(pd.DataFrame): DataFrame to standardize
    @time(int): Time since first diagnostic in weeks
    @diag_num(int): The number diagnostic that it is on
    
    Returns:
    @df(pd.DataFrame): DataFrame that has been standardized
    """
    
    #Add in which week the data came from
    df["Calendar_Time(weeks)"]=time
    df["diag_num"] = diag_num
    #Standardize the column names to be the same (i.e Capacity (Ahr) -> Capacity (Ah))
    df = standardize_col_names(df)
    #Remove row if it starts with just nan values
    df = df[df['Cycle'].notna()]
    
    return df
   
def read_data_file(file_path, encoding="iso-8859-1"):
    """
    This function essentially opens the file, searches for the number of header lines.
    Where the header is stopped if the "volt is found in a row typically indicating a 
    voltage column. Then it uses this information to return a dataframe without the header
    and separately the information that was in the header
    
    Args:
    @file_path(str): Path to file of interest
    @encoding(str): Encoding with which to try to open the file
    
    
    Returns:
    @data_file_df(pd.DataFrame): Dataframe without the header
    @header(str): The lines of the header in the datafile
    """
    
    #get header and number of header lines
    with open(file_path, 'r', encoding=encoding) as file:
            num_header_lines = 0
            header = ""
            while True:
                header_line = next(file)
                #If the word voltage is there then we are in the data columns
                if "volt" in header_line.casefold():
                    break
                else: 
                    header = header+header_line
                    num_header_lines+=1
    #Use number of header lines to skip it when reading from csv
    data_file_df = pd.read_csv(file_path, sep="\t", skiprows=num_header_lines, encoding=encoding, index_col=False)
    
    return data_file_df, header


def standardize_col_names(df):
    """
    This function standardizes certain column names so that they are the same
    i.e. Capacity -> Capacity (Ah). It also converts some units to be the same
    such as Test Time (Hr) -> Test Time (s)
    
    Args:
    @df(pd.DataFrame): Dataframe with columns to normalize
    
    Returns(pd.DataFrame): Dataframe with standardizes column names
    """
    cap_name = [x for x in df.columns if x.startswith("Cap")][0]
    energy_name = [x for x in df.columns if x.startswith("Ener")][0]
    volt_name = [x for x in df.columns if x.startswith("Volt")][0]
    curr_name = [x for x in df.columns if x.startswith("Curr")][0]
    cyc_name = [x for x in df.columns if x.startswith("Cyc")][0]
    mode_name = [x for x in df.columns if x.startswith("M")][0]
    test_time_name = [x for x in df.columns if x.startswith("Tes")][0]
    step_time_name = [x for x in df.columns if (x.startswith("Step Time") or x.startswith("StepTime"))][0]

    #If Time is in units of hours standardize to s
    if test_time_name=="Test Time (Hr)":
        df[test_time_name] = df[test_time_name]*(60*60)
    if step_time_name=="Step Time (Hr)":
        df[step_time_name] = df[step_time_name]*(60*60)
        
    #Standardize Current, Capacity, and Energy (ie. mA -> A, mAhr -> Ah)
    if "ma" in curr_name.lower():
        df[curr_name] = df[curr_name]/1000
    if "mah" in cap_name.lower():
        df[cap_name] = df[cap_name]/1000
    if "mwh" in energy_name.lower():
        df[energy_name] = df[energy_name]/1000
    
    df = df.rename({cap_name: "Capacity (Ah)", energy_name: "Energy (Wh)",
                    volt_name: "Voltage (V)", curr_name: "Current (A)",
                    cyc_name: "Cycle", mode_name: "MD", test_time_name: "Test Time (s)",
                    step_time_name: "Step Time (s)"}, axis="columns")
    return df


def load_raw_obj(file_path):
    """
    This function converts the json file back in to a cellLife_data_object and returns it. Manually add each field 
    and convert certain json fields back in to pandas dataframes
    
    Args:
    @file_path(string): location to the file of interest
    
    Returns:
    @obj(cellLife_data_object): reconstructed cellLife_raw_obj
    """
    
    with open(file_path, 'r') as openfile:
         json_file = json.load(openfile)
            
    
    meta_data = json_file["meta_data"]
    raw_data = pd.read_json(json_file["raw_data"])
    comment = json_file["comment"]
    obj = cellLife_raw_obj(meta_data=meta_data, raw_data=raw_data, comment=comment)
    return obj

class cellLife_raw_obj():
    def __init__(self, meta_data, raw_data, comment="N/A"):
        """
        Constructor for cellLife_data_object
        Args:
        @meta_data(Dict): Dictionary with key being the week, value is all the header files
        @raw_data(pd.DataFrame): concatentation of all raw data with the inclusion of Calendar 
            time and diagnostic num column. Nothing else is changed.
        @comment(string): A string commenting on the data. For example: week 13 has a mistake. 
        """
        self.meta_data = meta_data
        self.raw_data  = raw_data
        self.comment   = comment
        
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
        dict_to_save = {"meta_data":self.meta_data, "raw_data":self.raw_data.to_json(),
                       "comment": self.comment}
        #Open and save to json file
        with open(file_path, "w") as outfile:
            json.dump(dict_to_save, outfile)