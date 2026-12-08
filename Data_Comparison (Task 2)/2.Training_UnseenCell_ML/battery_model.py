"""
Created on Mon Apr 22 23:52:57 2024

@author: qianguanyu
"""

import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras
from keras import regularizers
import tensorflow as tf
from utils import plot_prediction
import json
import Handler_dataprocess as hprocess
import time


class BatteryModel:
    def __init__(self, early_pred_threshold=0.94):
        self.early_pred_threshold = early_pred_threshold
        self.train_set = None
        self.test_set = None
        self.df_cal_total = None
        self.df_cal_early = None
        self.df_cal_rest = None
        self.load_data()


    def load_data(self):

        train_path = '../Training_Data/Results_selection/train_set.json'
        test_path = '../Training_Data/Results_selection/test_set.json'

        with open(train_path, "r") as json_file:
            self.train_set = json.load(json_file)
        with open(test_path, "r") as json_file:
            self.test_set = json.load(json_file)

        soh_path = '../Training_Data/json_files/soh_files/'
        
        self.df_cal_total = pd.read_json(soh_path + f"df_cal_total_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)
        self.df_cal_early = pd.read_json(soh_path + f"df_cal_early_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)
        self.df_cal_rest = pd.read_json(soh_path + f"df_cal_rest_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)



    def prepare_datasets(self, batch_size, overlength):
        number_of_train = len(self.train_set)
        steps_per_epoch = number_of_train // batch_size
        sample_size = batch_size * steps_per_epoch

        # Randomly sample train_set for reproducibility
        random.seed(42)
        self.train_set = random.sample(self.train_set, sample_size)

        # Select data for train and test cells.
        df_cal_early_train = self.df_cal_early[self.df_cal_early["Cell_id"].isin(self.train_set)]
        df_cal_rest_train = self.df_cal_rest[self.df_cal_rest["Cell_id"].isin(self.train_set)]
        df_cal_early_test  = self.df_cal_early[self.df_cal_early["Cell_id"].isin(self.test_set)]
        df_cal_rest_test   = self.df_cal_rest[self.df_cal_rest["Cell_id"].isin(self.test_set)]

        # Use the early segment length from the first training cell as the fixed input length.
        ref_early = df_cal_early_train[df_cal_early_train["Cell_id"] == self.train_set[0]]
        input_length = ref_early.shape[0]

        # For each training cell, the intended output length is (rest segment length + overlength).
        # Here, we use the maximum output length over all training cells to allocate a fixed shape.
        train_output_lengths = []
        for cell_id in self.train_set:
            n_rest = df_cal_rest_train[df_cal_rest_train["Cell_id"] == cell_id].shape[0]
            train_output_lengths.append(n_rest + overlength)
        output_length = max(train_output_lengths)

        # Similarly for test cells.
        test_output_lengths = []
        for cell_id in self.test_set:
            n_rest = df_cal_rest_test[df_cal_rest_test["Cell_id"] == cell_id].shape[0]
            test_output_lengths.append(n_rest + overlength)
        test_output_length = max(test_output_lengths)

        # Pre-allocate arrays.
        x_train = np.zeros((sample_size, input_length, 1))
        x_train_not = np.zeros((sample_size, output_length, 1))
        y_train = np.zeros((sample_size, output_length, 1))

        x_test = np.zeros((len(self.test_set), input_length, 1))
        x_test_not = np.zeros((len(self.test_set), test_output_length, 1))
        y_test = np.zeros((len(self.test_set), test_output_length, 1))

        # Process each training cell.
        for i, cell_id in enumerate(self.train_set):
            # --- Early segment ---
            early_series = df_cal_early_train[df_cal_early_train["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            # Enforce fixed input_length: pad if too short, or trim if too long.
            if early_series.shape[0] < input_length:
                diff = input_length - early_series.shape[0]
                pad_value = early_series[-1] if early_series.size > 0 else 0
                early_series = np.concatenate((early_series, np.full(diff, pad_value)))
            elif early_series.shape[0] > input_length:
                early_series = early_series[:input_length]
            x_train[i, :, 0] = early_series

            # --- Combined output: last 'overlength' of early + full rest segment ---
            rest_series = df_cal_rest_train[df_cal_rest_train["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            combined = np.concatenate((x_train[i, -overlength:, 0], rest_series), axis=0)
            # Adjust combined to exactly match output_length.
            if combined.shape[0] < output_length:
                diff = output_length - combined.shape[0]
                pad_value = combined[-1] if combined.size > 0 else 0
                combined = np.concatenate((combined, np.full(diff, pad_value)))
            elif combined.shape[0] > output_length:
                combined = combined[:output_length]
            y_train[i, :, 0] = combined

        # Process each test cell similarly.
        for i, cell_id in enumerate(self.test_set):
            early_series = df_cal_early_test[df_cal_early_test["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            if early_series.shape[0] < input_length:
                diff = input_length - early_series.shape[0]
                pad_value = early_series[-1] if early_series.size > 0 else 0
                early_series = np.concatenate((early_series, np.full(diff, pad_value)))
            elif early_series.shape[0] > input_length:
                early_series = early_series[:input_length]
            x_test[i, :, 0] = early_series

            rest_series = df_cal_rest_test[df_cal_rest_test["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            combined = np.concatenate((x_test[i, -overlength:, 0], rest_series), axis=0)
            if combined.shape[0] < test_output_length:
                diff = test_output_length - combined.shape[0]
                pad_value = combined[-1] if combined.size > 0 else 0
                combined = np.concatenate((combined, np.full(diff, pad_value)))
            elif combined.shape[0] > test_output_length:
                combined = combined[:test_output_length]
            y_test[i, :, 0] = combined

        return x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, steps_per_epoch

    

    #changed input here
    def prepare_xx(self, x_train, x_test, input_length):

        train_set = self.train_set
        test_set = self.test_set

        xx_train=np.zeros((len(train_set),input_length,2))
        
        for kkk in range (0,len(train_set)):
            xx_train[kkk,:,:]=np.hstack((x_train[kkk,:,:],-x_train[kkk,:,:]))
            
            
        xx_test=np.zeros((len(test_set),input_length,2))
            
        for jjj in range (0,len(test_set)):
            xx_test[jjj,:,:]=np.hstack((x_test[jjj,:,:],-x_test[jjj,:,:]))
        
        return xx_train, xx_test
    
    

    def build_model(self, num_input_features, num_output_features, layers, learning_rate):
        
        keras.backend.clear_session()
        
        learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=10000,
            decay_rate=0.9)
        
        ### change optimizer here
        optimiser = tf.keras.optimizers.Adam(learning_rate=learning_rate_schedule)

        ##add reg here
        #reg = regularizers.l2(0.000001)
        reg = regularizers.l2(0.000001)

        encoder_inputs = keras.layers.Input(shape=(None, num_input_features))
        encoder_cells = [keras.layers.GRUCell(hidden_neurons, 
                                              kernel_regularizer=reg, 
                                              recurrent_regularizer = reg, 
                                              bias_regularizer = reg ) for hidden_neurons in layers]
        encoder = keras.layers.RNN(encoder_cells, return_state=True)
        encoder_outputs_and_states = encoder(encoder_inputs)
        encoder_states = encoder_outputs_and_states[1:]

        decoder_inputs = keras.layers.Input(shape=(None, num_output_features))
        decoder_cells = [keras.layers.GRUCell(hidden_neurons, kernel_regularizer=reg, 
                                              recurrent_regularizer = reg,
                                              bias_regularizer = reg ) for hidden_neurons in layers]
        
        decoder = keras.layers.RNN(decoder_cells, return_sequences=True, return_state=True)
        decoder_outputs_and_states = decoder(decoder_inputs, initial_state=encoder_states)
        decoder_outputs = decoder_outputs_and_states[0]

        decoder_dense = keras.layers.Dense(num_output_features, activation='linear', kernel_regularizer=reg, bias_regularizer = reg)
        decoder_outputs = decoder_dense(decoder_outputs)

        model = keras.models.Model(inputs=[encoder_inputs, decoder_inputs], outputs=decoder_outputs)
        model.compile(optimizer=optimiser, loss="mse")
        
        return model, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense



    def train_model(self, model, x_train, y_train, x_train_not, x_test, y_test, x_test_not, epochs, batch_size):
        
        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=20,
            verbose=1,
            mode='min',
            restore_best_weights=True)
        
        ### make verbos slient
        history = model.fit(
            (x_train, x_train_not),
            y_train,
            batch_size=batch_size,
            validation_data=((x_test, x_test_not), y_test),
            epochs=epochs,
            verbose=0,
            callbacks=[early_stopping_callback])

        return history

    def plot_loss(self, history):
        plt.plot(history.history['loss'], 'o')
        plt.plot(history.history['val_loss'], 'o')
        plt.title('Model loss trajectory')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'val'], loc='upper left')
        plt.show()


    #Use for testing and prdicting

    def build_inference_models(self,encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense, layers):

        encoder_predict_model = keras.models.Model(encoder_inputs, encoder_states)
        decoder_states_inputs = []
        for hidden_neurons in layers[::-1]:
            decoder_states_inputs.append(keras.layers.Input(shape=(hidden_neurons,)))

        decoder_outputs_and_states = decoder(decoder_inputs, initial_state=decoder_states_inputs)
        decoder_outputs = decoder_outputs_and_states[0]
        decoder_states = decoder_outputs_and_states[1:]
        decoder_outputs = decoder_dense(decoder_outputs)

        decoder_predict_model = keras.models.Model([decoder_inputs] + decoder_states_inputs,[decoder_outputs] + list(decoder_states))

        return encoder_predict_model, decoder_predict_model


    def predict(self, x, encoder_predict_model, decoder_predict_model, num_steps_to_predict, batch_size):

        y_predicted = []

        # Encode the values as a state vector
        states = encoder_predict_model.predict(x)

        # The states must be a list
        if not isinstance(states, list):
            states = [states]

        # Generate first value of the decoder input sequence
        decoder_input = np.zeros((x.shape[0], 1, 1))


        for _ in range(num_steps_to_predict):
            outputs_and_states = decoder_predict_model.predict(
            [decoder_input] + states, batch_size=batch_size)
            output = outputs_and_states[0]
            states = outputs_and_states[1:]

            # add predicted value
            y_predicted.append(output)

        return np.concatenate(y_predicted, axis=1)



    def calculate_pred(self,x_test, y_test, encoder_predict_model, decoder_predict_model, batch_size):
        numberoftest, input_length, _ = x_test.shape
        _, output_length, _ = y_test.shape

        num_steps_to_predict = output_length
        xx_test = np.zeros((numberoftest, input_length, 2))

        # Prepare both positive x_test sequence and negative x_test sequence
        for kkk in range(numberoftest):
            xx_test[kkk, :, :] = np.hstack((x_test[kkk, :, :], -x_test[kkk, :, :]))

        y_test_predicted = self.predict(xx_test, encoder_predict_model, decoder_predict_model, num_steps_to_predict, batch_size)

        return y_test_predicted
    

    ###Store data and plot
    def process_results(self, x_test, y_test, y_test_predicted, savefilename, overlength = 2, test_or_train = ""):

        if test_or_train == "test":

            test_set =self.test_set

        elif test_or_train == "train":
            test_set =self.train_set

        rmse_y = [None] * len(test_set)
        df_cal = self.df_cal_total.copy()
        df_cal_new = pd.DataFrame()

        for index, cell_id in enumerate(test_set):
            df_cal_single = df_cal[df_cal["Cell_id"] == cell_id].copy()  # Use .copy() to avoid setting values on a slice of the dataframe 
            calendar_week_pred = np.concatenate((x_test[index, :, :], y_test_predicted[index, overlength:, :]), axis=0)
            df_cal_single["Calendar_DateTime(days)_pred"] = calendar_week_pred
            df_cal_single["q_dis_rel_pred"] = np.interp(df_cal_single["Calendar_DateTime(days)"].values, \
                                                    calendar_week_pred.reshape(-1,), \
                                                    df_cal_single["q_dis_rel"].values,right=np.nan)
            # Concatenate the dataframes vertically
            df_cal_new = pd.concat([df_cal_new, df_cal_single], ignore_index=True)

        # Select less than 10 random examples to plot
        test_subset = random.sample(test_set, min(10, len(test_set)))

        for index, cell_id in enumerate(test_subset):
            df_cal_single = df_cal[df_cal["Cell_id"] == cell_id].copy()  # Use .copy() to avoid setting values on a slice of the dataframe
            info_row = df_cal_single.iloc[0]
            rmse_y[index] = np.sqrt(np.mean((y_test[index, :, :] - y_test_predicted[index, :, :])**2))
            legend_title = f"{cell_id} {info_row['Cell_type']} {info_row['Temperature']} {info_row['SOC']} RMSE {round(rmse_y[index], 2)} Weeks"
            plot_prediction(x_test[index, :, :], y_test[index, overlength:, :], y_test_predicted[index, overlength:, :], title_info=legend_title + " " + savefilename)

        # Generate a unique index based on timestamp
        timestamp = int(time.time())  # Get current timestamp
        # Use the timestamp in your filename
        filename = f"../Training_Data/pred_and_fit/df_cal_{savefilename}_lstm_{timestamp}.json"
        # Save the DataFrame to a JSON file (moved outside of the loop)
        df_cal_new.to_json(filename, orient='records', lines=True)

        return filename

        


# Example usage:
if __name__ == "__main__":
    battery_model = BatteryModel()
    x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length = battery_model.prepare_datasets(batch_size=10, overlength=2)
    model = battery_model.build_model(num_input_features=2, num_output_features=1, layers=[3, 3], learning_rate=0.01)
    history = battery_model.train_model(model, x_train, y_train, x_train_not, x_test, y_test, x_test_not, epochs=10, batch_size=10)
    battery_model.plot_loss(history)
