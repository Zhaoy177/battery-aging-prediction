import json
import pandas as pd
from importlib import reload
import Handler_dataprocess as hprocess
reload(hprocess)
import copy
import time
from battery_model import BatteryModel

def training(soh, repeat_time, lr = 0.01, batch_size = 20, epochs=1000):
    ###
    df_path = "../Training_Data/json_files/df_files/df_cal_enhanced.json"
    train_path = '../Training_Data/Results_selection/train_set.json'
    test_path = '../Training_Data/Results_selection/test_set.json'
    df_cal = pd.read_json(df_path, lines = True)
    ###
    timestamp = int(time.time())  # Get current timestamp
    train_length_list = []


    ################# how to understand withold_flg 0 is very important #################
    conditions_base = {
        'Cell_type': {
            'values': ['K2 Energy LFP18650E', 'Tenergy 302030', 'Panasonic NCR18650GA', 'Panasonic NCR18650B',
                    'K2 Energy LFP18650P', 'Ultralife UBP001', 'Ultralife 502030', 'Sony-Murata US18650VTC6'],
            'withhold_flg': [0.5,  -1,  0.5,  0.5,  0.5,  -1,  -1,  -1] # High-Priority logic: can be 0 or 1 or -1 or 0.5, -1 means in neither sets, 
            # 1 means in test set, 0 mean in train set, if it is 0.5 meaning need to split, however, this 0.5 does not
            # decide how to split, just to give the right to temperature pos_flg
        },
        'Temperature-SOC': {
            'values': [[24, 50], [45, 50], [60, 50], [24, 100], [45, 100], [60, 100]],
            'pos_flg':[0,      0,       0,       0,        0,     0]
            # Low-priority logic: can be 0 or 1 or -1 or (0,1), -1 means in neither sets
            # 1 means in test set, 0 mean in train set, the anything in (0,1) means the percentage that go to test set
        }
    }
    
    temp2test_index_set = [0, 1, 2] 
    ################################################# Start predicting #################################################


    for rep_i in range(0, repeat_time, 1):
        df_res = pd.DataFrame(columns = ["cell_type_undertest", "train_set", "test_set", "filename_train", \
                                        "filename_test"])

        for cond_index in temp2test_index_set:
            test_set_sup = []        
            train_set_sup = []
            filename_train_sup = []
            filename_test_sup = []
            temp_undertest = []

            conditions = copy.deepcopy(conditions_base)
            conditions['Temperature-SOC']["pos_flg"][cond_index] = 1  # this is for 50% SOC
            conditions['Temperature-SOC']["pos_flg"][cond_index+3] = 1 # this is for 100% SOC

            train_set, test_set = hprocess.data_split_adv2(df_cal, conditions, test_essence_flg = 1)

            if len(test_set) != 0 and len(train_set) != 0 :

                with open(train_path, "w") as json_file:
                    json.dump(train_set, json_file, indent = 4)

                with open(test_path, "w") as json_file:
                    json.dump(test_set, json_file, indent = 4)

                print("number of train = " + str(len(train_set)))
                train_length_list.append(len(train_set))

                ######################################################
                
                batch_size_train = len(train_set)//batch_size + 1 #<--------------------------------------------------

                battery_model = BatteryModel(early_pred_threshold = soh)

                #batch_size here
                
                (x_train, 
                    y_train, 
                    x_train_not, 
                    x_test, y_test, 
                    x_test_not, 
                    input_length, 
                    output_length, 
                    steps_per_epoch) = battery_model.prepare_datasets(batch_size =batch_size_train, overlength = 2) # <------



                xx_train, xx_test = battery_model.prepare_xx(x_train, x_test, input_length)
                
                #hyperparamters are here

                (model, 
                    encoder_inputs, 
                    encoder_states,
                    decoder_inputs,
                    decoder, 
                    decoder_dense) = battery_model.build_model(num_input_features = 2 , 
                                                            num_output_features = 1, 
                                                            layers = [3,3], 
                                                            learning_rate = lr) # <------
                

                #hyperparamters are here
                history = battery_model.train_model(model, 
                                                    xx_train, 
                                                    y_train, 
                                                    x_train_not, 
                                                    xx_test, 
                                                    y_test, 
                                                    x_test_not, 
                                                    epochs, 
                                                    steps_per_epoch)

                encoder_predict_model, decoder_predict_model = battery_model.build_inference_models(encoder_inputs, 
                                                                                                    encoder_states, 
                                                                                                    decoder_inputs, 
                                                                                                    decoder, 
                                                                                                    decoder_dense, 
                                                                                                    layers= [3,3])

                y_train_fitted = battery_model.calculate_pred(x_train, 
                                                                y_train, 
                                                                encoder_predict_model, 
                                                                decoder_predict_model, 
                                                                batch_size = steps_per_epoch)

                y_test_predicted = battery_model.calculate_pred(x_test, 
                                                                y_test, 
                                                                encoder_predict_model, 
                                                                decoder_predict_model, 
                                                                batch_size = steps_per_epoch)
                
                filename_train = battery_model.process_results(x_train, y_train, y_train_fitted, "fitted", test_or_train = "train")
                filename_test = battery_model.process_results(x_test, y_test, y_test_predicted, "predicted", test_or_train = "test")
                
                ##############################

                display("save as " + filename_train + " and " + filename_test)
                        
                filename_train_sup.extend([filename_train])
                filename_test_sup.extend([filename_test])
                train_set_sup.extend(train_set)
                test_set_sup.extend(test_set)

            temp_undertest.extend([conditions['Cell_type']["values"][cond_index]])
        
            new_row = [temp_undertest, train_set_sup, test_set_sup, filename_train_sup, filename_test_sup]
        
            #df_res = df_res.append(pd.Series(new_row, df_res.columns), ignore_index = True)
            df_res = pd.concat([df_res,pd.DataFrame([new_row], columns=df_res.columns)], ignore_index=True)

        # Use the timestamp in your filename
        filename = f"../Training_Data/Results_selection/df_res_{timestamp}_rep_{rep_i}.json"
        # Save the DataFrame to a JSON file (moved outside of the loop)
        df_res.to_json(filename, orient='records', lines=True)
