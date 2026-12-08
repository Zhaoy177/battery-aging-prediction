"""
Task1-specific GRU that predicts future q_dis_rel directly on the known future
calendar grid, without interpolating over the test cell's true SOH curve.

This keeps the task1 implementation isolated inside the experiment workspace
while preserving the surrounding product/split/visualization pipeline.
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

import Handler_dataprocess as hprocess  # noqa: F401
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
        self.x_train_time = None
        self.x_test_time = None
        self.decoder_train_time = None
        self.decoder_test_time = None
        self.last_augmentation_count = 0
        self._model = None
        self.overlength = 2
        self.load_data()

    def load_data(self):
        data_root = Path(os.environ.get("BAP_DATA_ROOT", "../Training_Data")).resolve()
        train_path = data_root / "Results_selection" / "train_set.json"
        test_path = data_root / "Results_selection" / "test_set.json"

        with open(train_path, "r", encoding="utf-8") as json_file:
            self.train_set = json.load(json_file)
        with open(test_path, "r", encoding="utf-8") as json_file:
            self.test_set = json.load(json_file)

        soh_path = data_root / "json_files" / "soh_files"
        tag = str(int(self.early_pred_threshold * 100))
        self.df_cal_total = pd.read_json(soh_path / f"df_cal_total_soh_{tag}.json", lines=True)
        self.df_cal_early = pd.read_json(soh_path / f"df_cal_early_soh_{tag}.json", lines=True)
        self.df_cal_rest = pd.read_json(soh_path / f"df_cal_rest_soh_{tag}.json", lines=True)
        max_time = float(self.df_cal_total["Calendar_DateTime(days)"].max())
        self.time_scale = max(max_time, 1.0)

    def prepare_datasets(self, batch_size, overlength):
        self.overlength = int(overlength)
        number_of_train = len(self.train_set)
        steps_per_epoch = max(1, number_of_train // batch_size)
        sample_size = min(number_of_train, batch_size * steps_per_epoch)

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
        y_train = np.zeros((sample_size, output_length, 3))
        x_train_time = np.zeros((sample_size, input_length, 1))

        x_test = np.zeros((len(self.test_set), input_length, 1))
        x_test_not = np.zeros((len(self.test_set), test_output_length, 1))
        y_test = np.zeros((len(self.test_set), test_output_length, 3))
        x_test_time = np.zeros((len(self.test_set), input_length, 1))

        for i, cell_id in enumerate(self.train_set):
            early_block = df_cal_early_train[df_cal_early_train["Cell_id"] == cell_id].sort_values("Calendar_DateTime(days)")
            rest_block = df_cal_rest_train[df_cal_rest_train["Cell_id"] == cell_id].sort_values("Calendar_DateTime(days)")

            early_q = early_block["q_dis_rel"].to_numpy()
            early_t = (early_block["Calendar_DateTime(days)"].to_numpy() / self.time_scale).astype(float)
            rest_q = rest_block["q_dis_rel"].to_numpy()
            rest_t = (rest_block["Calendar_DateTime(days)"].to_numpy() / self.time_scale).astype(float)

            x_train[i, :, 0] = early_q[:input_length]
            x_train_time[i, :, 0] = early_t[:input_length]

            q_combined = np.concatenate((x_train[i, -overlength:, 0], rest_q), axis=0)
            t_combined = np.concatenate((x_train_time[i, -overlength:, 0], rest_t), axis=0)
            valid_len = q_combined.shape[0]
            if q_combined.shape[0] < output_length:
                diff = output_length - q_combined.shape[0]
                q_pad = q_combined[-1] if q_combined.size else 0.0
                t_pad_step = np.median(np.diff(t_combined)) if t_combined.size > 1 else (1.0 / self.time_scale)
                t_pad_start = t_combined[-1] if t_combined.size else 0.0
                q_combined = np.concatenate((q_combined, np.full(diff, q_pad)))
                t_combined = np.concatenate((t_combined, t_pad_start + t_pad_step * np.arange(1, diff + 1)))
            elif q_combined.shape[0] > output_length:
                q_combined = q_combined[:output_length]
                t_combined = t_combined[:output_length]
            mask = np.zeros(output_length, dtype=float)
            mask[:valid_len] = 1.0
            weights = np.zeros(output_length, dtype=float)
            if valid_len > 0:
                weights[:valid_len] = 1.5
                seam_end = min(valid_len, 8)
                half_idx = valid_len // 2
                weights[:seam_end] = 4.0
                weights[half_idx:valid_len] = np.maximum(weights[half_idx:valid_len], 3.0)
            y_train[i, :, 0] = q_combined
            y_train[i, :, 1] = mask
            y_train[i, :, 2] = weights
            x_train_not[i, :, 0] = t_combined

        for i, cell_id in enumerate(self.test_set):
            early_block = df_cal_early_test[df_cal_early_test["Cell_id"] == cell_id].sort_values("Calendar_DateTime(days)")
            rest_block = df_cal_rest_test[df_cal_rest_test["Cell_id"] == cell_id].sort_values("Calendar_DateTime(days)")

            early_q = early_block["q_dis_rel"].to_numpy()
            early_t = (early_block["Calendar_DateTime(days)"].to_numpy() / self.time_scale).astype(float)
            rest_q = rest_block["q_dis_rel"].to_numpy()
            rest_t = (rest_block["Calendar_DateTime(days)"].to_numpy() / self.time_scale).astype(float)

            x_test[i, :, 0] = early_q[:input_length]
            x_test_time[i, :, 0] = early_t[:input_length]

            q_combined = np.concatenate((x_test[i, -overlength:, 0], rest_q), axis=0)
            t_combined = np.concatenate((x_test_time[i, -overlength:, 0], rest_t), axis=0)
            valid_len = q_combined.shape[0]
            if q_combined.shape[0] < test_output_length:
                diff = test_output_length - q_combined.shape[0]
                q_pad = q_combined[-1] if q_combined.size else 0.0
                t_pad_step = np.median(np.diff(t_combined)) if t_combined.size > 1 else (1.0 / self.time_scale)
                t_pad_start = t_combined[-1] if t_combined.size else 0.0
                q_combined = np.concatenate((q_combined, np.full(diff, q_pad)))
                t_combined = np.concatenate((t_combined, t_pad_start + t_pad_step * np.arange(1, diff + 1)))
            elif q_combined.shape[0] > test_output_length:
                q_combined = q_combined[:test_output_length]
                t_combined = t_combined[:test_output_length]
            mask = np.zeros(test_output_length, dtype=float)
            mask[:valid_len] = 1.0
            weights = np.zeros(test_output_length, dtype=float)
            if valid_len > 0:
                weights[:valid_len] = 1.5
                seam_end = min(valid_len, 8)
                half_idx = valid_len // 2
                weights[:seam_end] = 4.0
                weights[half_idx:valid_len] = np.maximum(weights[half_idx:valid_len], 3.0)
            y_test[i, :, 0] = q_combined
            y_test[i, :, 1] = mask
            y_test[i, :, 2] = weights
            x_test_not[i, :, 0] = t_combined

        self.x_train_time = x_train_time
        self.x_test_time = x_test_time
        self.decoder_train_time = x_train_not
        self.decoder_test_time = x_test_not

        return x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, steps_per_epoch

    def prepare_xx(self, x_train, x_test, input_length):
        xx_train = np.zeros((x_train.shape[0], input_length, 2))
        for idx in range(x_train.shape[0]):
            xx_train[idx, :, 0] = x_train[idx, :, 0]
            xx_train[idx, :, 1] = self.x_train_time[idx, :, 0]

        xx_test = np.zeros((x_test.shape[0], input_length, 2))
        for idx in range(x_test.shape[0]):
            xx_test[idx, :, 0] = x_test[idx, :, 0]
            xx_test[idx, :, 1] = self.x_test_time[idx, :, 0]

        return xx_train, xx_test

    def sequence_loss(self, y_true, y_pred):
        target = y_true[:, :, :1]
        mask = y_true[:, :, 1:2]
        weights = y_true[:, :, 2:3]
        weighted_mask = mask * tf.maximum(weights, 1e-6)

        sq_err = tf.square(target - y_pred) * weighted_mask
        mse = tf.reduce_sum(sq_err) / tf.maximum(tf.reduce_sum(weighted_mask), 1e-6)

        true_diff = target[:, 1:, :] - target[:, :-1, :]
        first_diff = y_pred[:, 1:, :] - y_pred[:, :-1, :]
        pair_mask = mask[:, 1:, :] * mask[:, :-1, :]
        pair_weights = tf.maximum(weights[:, 1:, :], weights[:, :-1, :]) * pair_mask
        monotonic_penalty = tf.reduce_sum(tf.nn.relu(first_diff) * pair_weights) / tf.maximum(
            tf.reduce_sum(pair_weights), 1e-6
        )
        slope_match_penalty = tf.reduce_sum(tf.square(first_diff - true_diff) * pair_weights) / tf.maximum(
            tf.reduce_sum(pair_weights), 1e-6
        )
        slope_change = first_diff[:, 1:, :] - first_diff[:, :-1, :]
        slope_mask = pair_mask[:, 1:, :] * pair_mask[:, :-1, :]
        slope_weights = tf.maximum(pair_weights[:, 1:, :], pair_weights[:, :-1, :]) * slope_mask
        smoothness_penalty = tf.reduce_sum(tf.square(slope_change) * slope_weights) / tf.maximum(
            tf.reduce_sum(slope_weights), 1e-6
        )

        seq_len = tf.shape(target)[1]
        step_idx = tf.cast(tf.range(seq_len - 1), tf.float32)[tf.newaxis, :, tf.newaxis]
        half_idx = tf.cast(seq_len - 1, tf.float32) * 0.5
        tail_boost = tf.where(step_idx >= half_idx, 1.0, 0.0)
        pred_drop = -first_diff
        true_drop = -true_diff
        tail_flat_penalty = tf.reduce_sum(
            tf.nn.relu(0.4 * true_drop - pred_drop) * pair_weights * tail_boost
        ) / tf.maximum(tf.reduce_sum(pair_weights * (1.0 + tail_boost)), 1e-6)

        seam_width = min(6, int(self.overlength) + 4)
        seam_target = target[:, :seam_width, :]
        seam_pred = y_pred[:, :seam_width, :]
        seam_penalty = tf.reduce_mean(tf.square(seam_target - seam_pred))

        return (
            mse
            + 0.8 * monotonic_penalty
            + 0.6 * slope_match_penalty
            + 0.15 * smoothness_penalty
            + 0.8 * seam_penalty
            + 0.4 * tail_flat_penalty
        )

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
        context = encoder_states[0] if len(encoder_states) == 1 else keras.layers.Concatenate()(encoder_states)
        context = keras.layers.LayerNormalization()(context)
        context = keras.layers.Dense(128, activation="swish", kernel_regularizer=reg, bias_regularizer=reg)(context)
        context_tiled = keras.layers.Lambda(
            lambda inputs: tf.repeat(inputs[0][:, tf.newaxis, :], tf.shape(inputs[1])[1], axis=1)
        )([context, decoder_inputs])
        last_known = keras.layers.Lambda(lambda z: z[:, -1:, :])(encoder_inputs)
        last_known_tiled = keras.layers.Lambda(
            lambda inputs: tf.repeat(inputs[0], tf.shape(inputs[1])[1], axis=1)
        )([last_known, decoder_inputs])
        rel_time = keras.layers.Subtract()(
            [
                decoder_inputs,
                keras.layers.Lambda(lambda z: z[:, :1, :])(decoder_inputs),
            ]
        )
        decoder_features = keras.layers.Concatenate(axis=-1)(
            [context_tiled, decoder_inputs, rel_time, last_known_tiled]
        )
        hidden = keras.layers.TimeDistributed(
            keras.layers.Dense(192, activation="swish", kernel_regularizer=reg, bias_regularizer=reg)
        )(decoder_features)
        hidden = keras.layers.TimeDistributed(
            keras.layers.Dense(128, activation="swish", kernel_regularizer=reg, bias_regularizer=reg)
        )(hidden)
        hidden = keras.layers.TimeDistributed(
            keras.layers.Dense(64, activation="swish", kernel_regularizer=reg, bias_regularizer=reg)
        )(hidden)
        raw_decrement = keras.layers.TimeDistributed(
            keras.layers.Dense(num_output_features, activation="sigmoid", kernel_regularizer=reg, bias_regularizer=reg)
        )(hidden)
        bounded_decrement = keras.layers.Lambda(lambda z: z * 0.0025)(raw_decrement)
        cumulative_drop = keras.layers.Lambda(lambda z: tf.cumsum(z, axis=1))(bounded_decrement)
        anchor_q = keras.layers.Lambda(lambda z: z[:, -1:, 0:1])(encoder_inputs)
        anchor_tiled = keras.layers.Lambda(
            lambda inputs: tf.repeat(inputs[0], tf.shape(inputs[1])[1], axis=1)
        )([anchor_q, decoder_inputs])
        decoder_outputs = keras.layers.Subtract()([anchor_tiled, cumulative_drop])

        model = keras.models.Model(inputs=[encoder_inputs, decoder_inputs], outputs=decoder_outputs)
        model.compile(optimizer=optimiser, loss=self.sequence_loss)
        self._model = model
        return model, encoder_inputs, encoder_states, decoder_inputs, None, None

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

    def build_inference_models(self, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense, layers):
        return self._model, None

    def calculate_pred(self, x_test, y_test, encoder_predict_model, decoder_predict_model, batch_size):
        _ = decoder_predict_model
        xx_test = self.prepare_xx(np.zeros((0, x_test.shape[1], 1)), x_test, x_test.shape[1])[1]
        return encoder_predict_model.predict((xx_test, self.decoder_test_time), batch_size=batch_size, verbose=0)

    def process_results(self, x_test, y_test, y_test_predicted, savefilename, overlength=2, test_or_train=""):
        test_set = self.test_set if test_or_train == "test" else self.train_set
        rmse_y = [None] * len(test_set)
        df_cal = self.df_cal_total.copy()
        df_cal_new = pd.DataFrame()

        pred_dir = Path(os.environ.get("BAP_PRED_AND_FIT_DIR", "../Training_Data/pred_and_fit")).resolve()
        pred_dir.mkdir(parents=True, exist_ok=True)

        for index, cell_id in enumerate(test_set):
            df_cal_single = df_cal[df_cal["Cell_id"] == cell_id].copy()
            df_cal_single = df_cal_single.sort_values("Calendar_DateTime(days)").copy()
            known_q = x_test[index, :, 0].reshape(-1)
            future_q = y_test_predicted[index, overlength:, 0].reshape(-1)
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
            rmse_y[index] = np.sqrt(np.mean((y_test[index, :, :1] - y_test_predicted[index, :, :]) ** 2))
            legend_title = (
                f"{cell_id} {info_row['Cell_type']} {info_row['Temperature']} {info_row['SOC']} "
                f"RMSE {round(float(rmse_y[index]), 4)} SOH"
            )
            plot_prediction(
                x_test[index, :, :],
                y_test[index, overlength:, :1],
                y_test_predicted[index, overlength:, :],
                title_info=legend_title + " " + savefilename,
            )

        timestamp = int(time.time())
        filename = pred_dir / f"df_cal_{savefilename}_lstm_{timestamp}.json"
        df_cal_new.to_json(filename, orient="records", lines=True)
        return str(filename)
