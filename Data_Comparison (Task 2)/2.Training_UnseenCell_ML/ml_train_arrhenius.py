import json
import pandas as pd
from importlib import reload
import Handler_dataprocess as hprocess
reload(hprocess)
import copy
import time
import torch
from battery_model_arrhenius import BatteryModel

def training(soh, repeat_time, lr = 0.01, batch_size = 20, epochs=1000, dropout=0.3):
    ###
    df_path = "../Training_Data/json_files/df_files/df_cal_enhanced.json"
    train_path = '../Training_Data/Results_selection/train_set.json'
    test_path = '../Training_Data/Results_selection/test_set.json'
    df_cal = pd.read_json(df_path, lines = True)
    ###
    timestamp = int(time.time())  # Get current timestamp
    train_length_list = []

    # Print GPU info at start
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("No GPU available")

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
                
                # OPTIMIZATION: Use reasonable batch sizes and data sizes
                min_batch_size = 16  # Minimum for GPU efficiency
                max_batch_size = 256  # Maximum for memory efficiency
                
                # Calculate effective batch size
                effective_batch_size = max(min_batch_size, min(batch_size, max_batch_size))
                
                # Limit dataset size to reasonable amount for faster processing
                max_samples = min(len(train_set), 500)  # Process max 500 samples for speed
                print(f"Processing {max_samples} samples from {len(train_set)} available")
                print(f"Using batch size: {effective_batch_size} (requested: {batch_size})")

                # Clear GPU memory before creating new model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print(f"GPU memory cleared: {torch.cuda.memory_allocated()/1e9:.2f} GB")

                battery_model = BatteryModel(early_pred_threshold = soh)

                # PURE GPU PREPROCESSING - All operations with torch tensors
                (x_train, 
                    y_train, 
                    x_train_not, 
                    x_test, y_test, 
                    x_test_not, 
                    input_length, 
                    output_length, 
                    steps_per_epoch) = battery_model.prepare_datasets_pure_gpu(batch_size=max_samples, overlength = 2)

                # PURE GPU FEATURE PREPARATION
                xx_train, xx_test = battery_model.prepare_xx_pure_gpu(x_train, x_test, input_length)
                
                # Build model with better architecture for GPU utilization
                model_layers = [12, 12]
                (model, 
                    encoder_inputs, 
                    encoder_states,
                    decoder_inputs,
                    decoder, 
                    decoder_dense) = battery_model.build_model(num_input_features = 2 , 
                                                            num_output_features = 1, 
                                                            layers = model_layers, 
                                                            learning_rate = lr, dropout=dropout)
                
                # OPTIMIZED GPU TRAINING
                print("Starting optimized GPU training...")
                if torch.cuda.is_available():
                    print(f"GPU memory before training: {torch.cuda.memory_allocated()/1e9:.2f} GB")
                    
                history = battery_model.train_model_optimized_gpu(model, 
                                                    xx_train,  # GPU tensor
                                                    y_train,   # GPU tensor
                                                    x_train_not,  # GPU tensor
                                                    xx_test,   # GPU tensor
                                                    y_test,    # GPU tensor
                                                    x_test_not,  # GPU tensor
                                                    epochs, 
                                                    effective_batch_size)
                
                if torch.cuda.is_available():
                    print(f"GPU memory after training: {torch.cuda.memory_allocated()/1e9:.2f} GB")

                encoder_predict_model, decoder_predict_model = battery_model.build_inference_models(encoder_inputs, 
                                                                                                    encoder_states, 
                                                                                                    decoder_inputs, 
                                                                                                    decoder, 
                                                                                                    decoder_dense, 
                                                                                                    layers= model_layers)

                # OPTIMIZED GPU PREDICTIONS
                print("Starting optimized GPU predictions...")
                y_train_fitted = battery_model.calculate_pred_gpu(x_train,  # GPU tensor
                                                                y_train,    # GPU tensor
                                                                encoder_predict_model, 
                                                                decoder_predict_model, 
                                                                batch_size = effective_batch_size)

                y_test_predicted = battery_model.calculate_pred_gpu(x_test,  # GPU tensor
                                                                y_test,     # GPU tensor
                                                                encoder_predict_model, 
                                                                decoder_predict_model, 
                                                                batch_size = effective_batch_size)
                
                print("Optimized GPU predictions completed")
                
                # Process results - handles GPU tensors, converts to CPU only for final output
                filename_train = battery_model.process_results_gpu(x_train, y_train, y_train_fitted, "fitted", test_or_train = "train")
                filename_test = battery_model.process_results_gpu(x_test, y_test, y_test_predicted, "predicted", test_or_train = "test")
                
                ##############################

                print("save as " + filename_train + " and " + filename_test)
                        
                filename_train_sup.extend([filename_train])
                filename_test_sup.extend([filename_test])
                train_set_sup.extend(train_set)
                test_set_sup.extend(test_set)

                # Clear GPU memory after each condition
                if torch.cuda.is_available():
                    del battery_model, model, xx_train, xx_test
                    torch.cuda.empty_cache()

            temp_undertest.extend([conditions['Cell_type']["values"][cond_index]])
        
            new_row = [temp_undertest, train_set_sup, test_set_sup, filename_train_sup, filename_test_sup]
        
            df_res = pd.concat([df_res,pd.DataFrame([new_row], columns=df_res.columns)], ignore_index=True)

        # Use the timestamp in your filename
        filename = f"../Training_Data/Results_selection/df_res_{timestamp}_rep_{rep_i}.json"
        # Save the DataFrame to a JSON file (moved outside of the loop)
        df_res.to_json(filename, orient='records', lines=True)