"""
Created on Mon Apr 22 23:52:57 2024

@author: qianguanyu
"""

import json
import os
import random
import time
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import regularizers

import Handler_dataprocess as hprocess
from utils import plot_prediction


class BatteryModel:
    def __init__(self, early_pred_threshold=0.94):
        self.early_pred_threshold = early_pred_threshold
        self.train_set = None
        self.test_set = None
        self.df_cal_total = None
        self.df_cal_early = None
        self.df_cal_rest = None
        self.time_scale = 1.0
        self.augmentation_multiplier = int(os.environ.get("BAP_GRU_AUG_MULTIPLIER", "2"))
        self.augmentation_min_train = int(os.environ.get("BAP_GRU_AUG_MIN_TRAIN", "14"))
        self.augmentation_noise = float(os.environ.get("BAP_GRU_AUG_NOISE", "0.0015"))
        self.last_augmentation_count = 0
        self.x_train_time = None
        self.x_test_time = None
        self.load_data()

    def sequence_loss(self, y_true, y_pred):
        mse = tf.reduce_mean(tf.square(y_true - y_pred))

        # Penalize upward jumps so the decoder learns a naturally non-increasing SOH.
        diffs = y_pred[:, 1:, :] - y_pred[:, :-1, :]
        monotonic_penalty = tf.reduce_mean(tf.nn.relu(diffs))

        # Penalize overly sharp curvature to discourage staircase-like forecasts.
        second_diffs = diffs[:, 1:, :] - diffs[:, :-1, :]
        smoothness_penalty = tf.reduce_mean(tf.square(second_diffs))

        return mse + 5.0 * monotonic_penalty + 0.5 * smoothness_penalty

    def _augment_training_sequences(self, x_train, y_train, x_train_not):
        number_of_train = x_train.shape[0]
        if number_of_train < 2:
            self.last_augmentation_count = 0
            return x_train, y_train, x_train_not
        if number_of_train >= self.augmentation_min_train or self.augmentation_multiplier <= 0:
            self.last_augmentation_count = 0
            return x_train, y_train, x_train_not

        synth_count = max(number_of_train, number_of_train * self.augmentation_multiplier)
        rng = np.random.default_rng(42)
        x_aug = np.zeros((synth_count, x_train.shape[1], x_train.shape[2]))
        y_aug = np.zeros((synth_count, y_train.shape[1], y_train.shape[2]))
        x_not_aug = np.zeros((synth_count, x_train_not.shape[1], x_train_not.shape[2]))

        for idx in range(synth_count):
            left, right = rng.choice(number_of_train, size=2, replace=False)
            weight = float(rng.uniform(0.35, 0.65))
            x_syn = weight * x_train[left] + (1.0 - weight) * x_train[right]
            y_syn = weight * y_train[left] + (1.0 - weight) * y_train[right]

            if self.augmentation_noise > 0:
                x_syn += rng.normal(0.0, self.augmentation_noise, size=x_syn.shape)
                y_syn += rng.normal(0.0, self.augmentation_noise, size=y_syn.shape)

            x_syn = np.minimum.accumulate(np.clip(x_syn, 0.0, 1.05), axis=0)
            y_syn = np.minimum.accumulate(np.clip(y_syn, 0.0, 1.05), axis=0)
            y_syn[0, 0] = x_syn[-1, 0]
            if y_syn.shape[0] > 1:
                y_syn[1:, 0] = np.minimum.accumulate(y_syn[1:, 0])
                y_syn[1:, 0] = np.minimum(y_syn[1:, 0], y_syn[0, 0])

            x_aug[idx] = x_syn
            y_aug[idx] = y_syn
            x_not_aug[idx, 0, 0] = x_syn[-1, 0]
            x_not_aug[idx, 1:, 0] = y_syn[:-1, 0]

        self.last_augmentation_count = synth_count
        return (
            np.concatenate([x_train, x_aug], axis=0),
            np.concatenate([y_train, y_aug], axis=0),
            np.concatenate([x_train_not, x_not_aug], axis=0),
        )

    def load_data(self):
        data_root = Path(os.environ.get("BAP_DATA_ROOT", "../Training_Data")).resolve()
        train_path = data_root / "Results_selection" / "train_set.json"
        test_path = data_root / "Results_selection" / "test_set.json"

        with open(train_path, "r") as json_file:
            self.train_set = json.load(json_file)
        with open(test_path, "r") as json_file:
            self.test_set = json.load(json_file)

        soh_path = data_root / "json_files" / "soh_files"
        tag = str(int(self.early_pred_threshold * 100))
        self.df_cal_total = pd.read_json(soh_path / f"df_cal_total_soh_{tag}.json", lines=True)
        self.df_cal_early = pd.read_json(soh_path / f"df_cal_early_soh_{tag}.json", lines=True)
        self.df_cal_rest = pd.read_json(soh_path / f"df_cal_rest_soh_{tag}.json", lines=True)
        self.time_scale = float(self.df_cal_total["Calendar_DateTime(days)"].max())
        if self.time_scale <= 0:
            self.time_scale = 1.0

    def prepare_datasets(self, batch_size, overlength):
        number_of_train = len(self.train_set)
        batch_size = max(1, int(batch_size))
        steps_per_epoch = max(1, number_of_train // batch_size)
        sample_size = batch_size * steps_per_epoch
        sample_size = min(sample_size, number_of_train)

        random.seed(42)
        self.train_set = random.sample(self.train_set, sample_size)

        df_cal_early_train = self.df_cal_early[self.df_cal_early["Cell_id"].isin(self.train_set)]
        df_cal_rest_train = self.df_cal_rest[self.df_cal_rest["Cell_id"].isin(self.train_set)]
        df_cal_early_test = self.df_cal_early[self.df_cal_early["Cell_id"].isin(self.test_set)]
        df_cal_rest_test = self.df_cal_rest[self.df_cal_rest["Cell_id"].isin(self.test_set)]

        ref_early = df_cal_early_train[df_cal_early_train["Cell_id"] == self.train_set[0]]
        input_length = ref_early.shape[0]

        train_output_lengths = []
        for cell_id in self.train_set:
            n_rest = df_cal_rest_train[df_cal_rest_train["Cell_id"] == cell_id].shape[0]
            train_output_lengths.append(n_rest + overlength)
        output_length = max(train_output_lengths)

        test_output_lengths = []
        for cell_id in self.test_set:
            n_rest = df_cal_rest_test[df_cal_rest_test["Cell_id"] == cell_id].shape[0]
            test_output_lengths.append(n_rest + overlength)
        test_output_length = max(test_output_lengths)

        x_train = np.zeros((sample_size, input_length, 1))
        x_train_not = np.zeros((sample_size, output_length, 1))
        y_train = np.zeros((sample_size, output_length, 1))
        x_train_time = np.zeros((sample_size, input_length, 1))

        x_test = np.zeros((len(self.test_set), input_length, 1))
        x_test_not = np.zeros((len(self.test_set), test_output_length, 1))
        y_test = np.zeros((len(self.test_set), test_output_length, 1))
        x_test_time = np.zeros((len(self.test_set), input_length, 1))

        for i, cell_id in enumerate(self.train_set):
            early_series = df_cal_early_train[df_cal_early_train["Cell_id"] == cell_id]["q_dis_rel"].values
            early_time_series = df_cal_early_train[df_cal_early_train["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            if early_series.shape[0] < input_length:
                diff = input_length - early_series.shape[0]
                pad_value = early_series[-1] if early_series.size > 0 else 0
                early_series = np.concatenate((early_series, np.full(diff, pad_value)))
                time_pad = early_time_series[-1] if early_time_series.size > 0 else 0
                early_time_series = np.concatenate((early_time_series, np.full(diff, time_pad)))
            elif early_series.shape[0] > input_length:
                early_series = early_series[:input_length]
                early_time_series = early_time_series[:input_length]
            x_train[i, :, 0] = early_series
            x_train_time[i, :, 0] = early_time_series / self.time_scale

            rest_series = df_cal_rest_train[df_cal_rest_train["Cell_id"] == cell_id]["q_dis_rel"].values
            combined = np.concatenate((x_train[i, -overlength:, 0], rest_series), axis=0)
            if combined.shape[0] < output_length:
                diff = output_length - combined.shape[0]
                pad_value = combined[-1] if combined.size > 0 else 0
                combined = np.concatenate((combined, np.full(diff, pad_value)))
            elif combined.shape[0] > output_length:
                combined = combined[:output_length]
            y_train[i, :, 0] = combined
            x_train_not[i, 0, 0] = x_train[i, -1, 0]
            x_train_not[i, 1:, 0] = y_train[i, :-1, 0]

        for i, cell_id in enumerate(self.test_set):
            early_series = df_cal_early_test[df_cal_early_test["Cell_id"] == cell_id]["q_dis_rel"].values
            early_time_series = df_cal_early_test[df_cal_early_test["Cell_id"] == cell_id]["Calendar_DateTime(days)"].values
            if early_series.shape[0] < input_length:
                diff = input_length - early_series.shape[0]
                pad_value = early_series[-1] if early_series.size > 0 else 0
                early_series = np.concatenate((early_series, np.full(diff, pad_value)))
                time_pad = early_time_series[-1] if early_time_series.size > 0 else 0
                early_time_series = np.concatenate((early_time_series, np.full(diff, time_pad)))
            elif early_series.shape[0] > input_length:
                early_series = early_series[:input_length]
                early_time_series = early_time_series[:input_length]
            x_test[i, :, 0] = early_series
            x_test_time[i, :, 0] = early_time_series / self.time_scale

            rest_series = df_cal_rest_test[df_cal_rest_test["Cell_id"] == cell_id]["q_dis_rel"].values
            combined = np.concatenate((x_test[i, -overlength:, 0], rest_series), axis=0)
            if combined.shape[0] < test_output_length:
                diff = test_output_length - combined.shape[0]
                pad_value = combined[-1] if combined.size > 0 else 0
                combined = np.concatenate((combined, np.full(diff, pad_value)))
            elif combined.shape[0] > test_output_length:
                combined = combined[:test_output_length]
            y_test[i, :, 0] = combined
            x_test_not[i, 0, 0] = x_test[i, -1, 0]
            x_test_not[i, 1:, 0] = y_test[i, :-1, 0]

        x_train, y_train, x_train_not = self._augment_training_sequences(x_train, y_train, x_train_not)
        if x_train.shape[0] != x_train_time.shape[0]:
            extra = x_train.shape[0] - x_train_time.shape[0]
            if extra > 0:
                x_train_time = np.concatenate([x_train_time, np.repeat(x_train_time[-1:, :, :], extra, axis=0)], axis=0)
        self.x_train_time = x_train_time
        self.x_test_time = x_test_time

        return x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, steps_per_epoch

    def prepare_xx(self, x_train, x_test, input_length):
        xx_train = np.zeros((x_train.shape[0], input_length, 2))
        for kkk in range(0, x_train.shape[0]):
            xx_train[kkk, :, 0] = x_train[kkk, :, 0]
            xx_train[kkk, :, 1] = self.x_train_time[kkk, :, 0]

        xx_test = np.zeros((x_test.shape[0], input_length, 2))
        for jjj in range(0, x_test.shape[0]):
            xx_test[jjj, :, 0] = x_test[jjj, :, 0]
            xx_test[jjj, :, 1] = self.x_test_time[jjj, :, 0]

        return xx_train, xx_test

    def build_model(self, num_input_features, num_output_features, layers, learning_rate):
        keras.backend.clear_session()

        learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=10000,
            decay_rate=0.9,
        )

        optimiser = tf.keras.optimizers.Adam(learning_rate=learning_rate_schedule)
        reg = regularizers.l2(0.000001)

        encoder_inputs = keras.layers.Input(shape=(None, num_input_features))
        encoder_cells = [
            keras.layers.GRUCell(
                hidden_neurons,
                kernel_regularizer=reg,
                recurrent_regularizer=reg,
                bias_regularizer=reg,
            )
            for hidden_neurons in layers
        ]
        encoder = keras.layers.RNN(encoder_cells, return_state=True)
        encoder_outputs_and_states = encoder(encoder_inputs)
        encoder_states = encoder_outputs_and_states[1:]

        decoder_inputs = keras.layers.Input(shape=(None, num_output_features))
        decoder_cells = [
            keras.layers.GRUCell(
                hidden_neurons,
                kernel_regularizer=reg,
                recurrent_regularizer=reg,
                bias_regularizer=reg,
            )
            for hidden_neurons in layers
        ]

        decoder = keras.layers.RNN(decoder_cells, return_sequences=True, return_state=True)
        decoder_outputs_and_states = decoder(decoder_inputs, initial_state=encoder_states)
        decoder_outputs = decoder_outputs_and_states[0]

        decoder_dense = keras.layers.Dense(
            num_output_features,
            activation="linear",
            kernel_regularizer=reg,
            bias_regularizer=reg,
        )
        decoder_outputs = decoder_dense(decoder_outputs)

        model = keras.models.Model(inputs=[encoder_inputs, decoder_inputs], outputs=decoder_outputs)
        model.compile(optimizer=optimiser, loss=self.sequence_loss)

        return model, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense

    def train_model(self, model, x_train, y_train, x_train_not, x_test, y_test, x_test_not, epochs, batch_size):
        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            verbose=1,
            mode="min",
            restore_best_weights=True,
        )

        history = model.fit(
            (x_train, x_train_not),
            y_train,
            batch_size=batch_size,
            validation_data=((x_test, x_test_not), y_test),
            epochs=epochs,
            verbose=0,
            callbacks=[early_stopping_callback],
        )

        return history

    def plot_loss(self, history):
        plt.plot(history.history["loss"], "o")
        plt.plot(history.history["val_loss"], "o")
        plt.title("Model loss trajectory")
        plt.ylabel("loss")
        plt.xlabel("epoch")
        plt.legend(["train", "val"], loc="upper left")
        plt.show()

    def build_inference_models(self, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense, layers):
        encoder_predict_model = keras.models.Model(encoder_inputs, encoder_states)
        decoder_states_inputs = []
        for hidden_neurons in layers[::-1]:
            decoder_states_inputs.append(keras.layers.Input(shape=(hidden_neurons,)))

        decoder_outputs_and_states = decoder(decoder_inputs, initial_state=decoder_states_inputs)
        decoder_outputs = decoder_outputs_and_states[0]
        decoder_states = decoder_outputs_and_states[1:]
        decoder_outputs = decoder_dense(decoder_outputs)

        decoder_predict_model = keras.models.Model(
            [decoder_inputs] + decoder_states_inputs,
            [decoder_outputs] + list(decoder_states),
        )

        return encoder_predict_model, decoder_predict_model

    def predict(self, x, encoder_predict_model, decoder_predict_model, num_steps_to_predict, batch_size):
        y_predicted = []
        states = encoder_predict_model.predict(x, verbose=0)
        if not isinstance(states, list):
            states = [states]

        decoder_input = x[:, -1:, :1].copy()

        for _ in range(num_steps_to_predict):
            outputs_and_states = decoder_predict_model.predict([decoder_input] + states, batch_size=batch_size, verbose=0)
            output = outputs_and_states[0]
            output = np.clip(output, 0.0, 1.05)
            states = outputs_and_states[1:]
            y_predicted.append(output)
            decoder_input = output

        return np.concatenate(y_predicted, axis=1)

    def calculate_pred(self, x_test, y_test, encoder_predict_model, decoder_predict_model, batch_size):
        numberoftest, input_length, _ = x_test.shape
        _, output_length, _ = y_test.shape

        num_steps_to_predict = output_length
        xx_test = self.prepare_xx(
            np.zeros((0, input_length, 1)),
            x_test,
            input_length,
        )[1]

        y_test_predicted = self.predict(xx_test, encoder_predict_model, decoder_predict_model, num_steps_to_predict, batch_size)
        return y_test_predicted

    def process_results(self, x_test, y_test, y_test_predicted, savefilename, overlength=2, test_or_train=""):
        if test_or_train == "test":
            test_set = self.test_set
        elif test_or_train == "train":
            test_set = self.train_set
        else:
            test_set = self.test_set

        rmse_y = [None] * len(test_set)
        df_cal = self.df_cal_total.copy()
        df_cal_new = pd.DataFrame()

        for index, cell_id in enumerate(test_set):
            df_cal_single = df_cal[df_cal["Cell_id"] == cell_id].copy()
            df_cal_single = df_cal_single.sort_values("Calendar_DateTime(days)").copy()
            known_q = x_test[index, :, 0].reshape(-1)
            future_q = y_test_predicted[index, overlength:, 0].reshape(-1)
            if len(future_q) > 0:
                future_q = np.clip(future_q, 0.0, 1.05)
            q_pred = np.concatenate((known_q, future_q), axis=0)
            if len(q_pred) < len(df_cal_single):
                pad_value = q_pred[-1] if len(q_pred) else float(df_cal_single["q_dis_rel"].iloc[-1])
                q_pred = np.concatenate((q_pred, np.full(len(df_cal_single) - len(q_pred), pad_value)))
            elif len(q_pred) > len(df_cal_single):
                q_pred = q_pred[: len(df_cal_single)]
            df_cal_single["Calendar_DateTime(days)_pred"] = df_cal_single["Calendar_DateTime(days)"].values.astype(float)
            df_cal_single["q_dis_rel_pred"] = q_pred
            df_cal_new = pd.concat([df_cal_new, df_cal_single], ignore_index=True)

        test_subset = random.sample(test_set, min(10, len(test_set)))
        for index, cell_id in enumerate(test_subset):
            df_cal_single = df_cal[df_cal["Cell_id"] == cell_id].copy()
            info_row = df_cal_single.iloc[0]
            rmse_y[index] = np.sqrt(np.mean((y_test[index, :, :] - y_test_predicted[index, :, :]) ** 2))
            legend_title = (
                f"{cell_id} {info_row['Cell_type']} {info_row['Temperature']} {info_row['SOC']} "
                f"RMSE {round(rmse_y[index], 4)} q_dis_rel"
            )
            plot_prediction(
                x_test[index, :, :],
                y_test[index, overlength:, :],
                y_test_predicted[index, overlength:, :],
                title_info=legend_title + " " + savefilename,
            )

        timestamp = int(time.time())
        data_root = Path(os.environ.get("BAP_DATA_ROOT", "../Training_Data")).resolve()
        pred_dir = data_root / "pred_and_fit"
        pred_dir.mkdir(parents=True, exist_ok=True)
        filename = pred_dir / f"df_cal_{savefilename}_lstm_{timestamp}.json"
        df_cal_new.to_json(filename, orient="records", lines=True)

        return str(filename)


if __name__ == "__main__":
    battery_model = BatteryModel()
    x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, _steps_per_epoch = battery_model.prepare_datasets(
        batch_size=10,
        overlength=2,
    )
    model = battery_model.build_model(num_input_features=2, num_output_features=1, layers=[3, 3], learning_rate=0.01)
    history = battery_model.train_model(model, x_train, y_train, x_train_not, x_test, y_test, x_test_not, epochs=10, batch_size=10)
    battery_model.plot_loss(history)
