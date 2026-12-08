"""
Created on Mon Apr 22 23:52:57 2024

@author: qianguanyu
"""

import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from utils import plot_prediction
import json
import Handler_dataprocess as hprocess
import time


class PhysicsInformedLoss(nn.Module):
    """Physics-informed loss that combines MSE with degradation physics"""
    def __init__(self, mse_weight=1.0, physics_weight=0.1, monotonic_weight=0.05):
        super(PhysicsInformedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.physics_weight = physics_weight
        self.monotonic_weight = monotonic_weight
        self.mse_loss = nn.MSELoss()
        
    def forward(self, predictions, targets, temperatures=None):
        """
        predictions: [batch, seq_len, 1] - model predictions
        targets: [batch, seq_len, 1] - ground truth
        temperatures: [batch] - temperature for each sample
        """
        batch_size, seq_len = predictions.shape[:2]
        
        # 1. Standard MSE loss
        mse_loss = self.mse_loss(predictions, targets)
        
        # 2. Physics constraint: degradation should follow Arrhenius behavior
        physics_loss = 0.0
        if temperatures is not None and batch_size > 1:
            # Compare degradation rates between different temperatures
            temp_unique = torch.unique(temperatures)
            if len(temp_unique) > 1:  # Only if we have different temperatures in batch
                for i in range(batch_size):
                    for j in range(i + 1, batch_size):
                        temp_diff = abs(temperatures[i] - temperatures[j])
                        if temp_diff > 5.0:  # Only compare significantly different temps
                            # Calculate degradation rates (negative slope)
                            rate_i = torch.mean(predictions[i, 1:] - predictions[i, :-1])
                            rate_j = torch.mean(predictions[j, 1:] - predictions[j, :-1])
                            
                            # Expected rate ratio from Arrhenius equation
                            temp_i_k = temperatures[i] + 273.15
                            temp_j_k = temperatures[j] + 273.15
                            R = 8.314
                            Ea = 0.7 * 1.602e-19 * 6.022e23
                            
                            expected_ratio = torch.exp(-Ea/R * (1/temp_i_k - 1/temp_j_k))
                            
                            # Avoid division by zero
                            if abs(rate_j) > 1e-8:
                                actual_ratio = rate_i / rate_j
                                # Penalize deviation from expected Arrhenius behavior
                                physics_loss += torch.abs(torch.log(torch.abs(actual_ratio) + 1e-8) - torch.log(expected_ratio + 1e-8))
        
        # 3. Monotonic degradation constraint (capacity should generally decrease)
        monotonic_loss = 0.0
        for b in range(batch_size):
            # Penalize positive jumps (capacity increases)
            diffs = predictions[b, 1:] - predictions[b, :-1]
            positive_jumps = torch.relu(diffs)  # Only positive changes
            monotonic_loss += torch.mean(positive_jumps)
        monotonic_loss /= batch_size
        
        # Combine losses
        total_loss = (self.mse_weight * mse_loss + 
                     self.physics_weight * physics_loss + 
                     self.monotonic_weight * monotonic_loss)
        
        return total_loss, {
            'mse': mse_loss.item(),
            'physics': physics_loss.item() if isinstance(physics_loss, torch.Tensor) else physics_loss,
            'monotonic': monotonic_loss.item()
        }


class BatteryModel:
    def __init__(self, early_pred_threshold=0.94):
        self.early_pred_threshold = early_pred_threshold
        self.train_set = None
        self.test_set = None
        
        # GPU data storage - everything on GPU
        self.df_cal_total_gpu = None
        self.df_cal_early_gpu = None
        self.df_cal_rest_gpu = None
        
        # Enhanced GPU setup
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.cuda.empty_cache()
            print(f"Using GPU: {torch.cuda.get_device_name()}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            self.device = torch.device('cpu')
            print("CUDA not available, using CPU")
            
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.load_data_to_gpu()

    def load_data_to_gpu(self):
        """Load all data directly to GPU tensors"""
        print("Loading data to GPU...")
        
        # Load JSON files (CPU-bound, unavoidable)
        train_path = '../Training_Data/Results_selection/train_set.json'
        test_path = '../Training_Data/Results_selection/test_set.json'

        with open(train_path, "r") as json_file:
            self.train_set = json.load(json_file)
        with open(test_path, "r") as json_file:
            self.test_set = json.load(json_file)

        soh_path = '../Training_Data/json_files/soh_files/'
        
        # Load pandas dataframes first (CPU-bound)
        df_cal_total = pd.read_json(soh_path + f"df_cal_total_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)
        df_cal_early = pd.read_json(soh_path + f"df_cal_early_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)
        df_cal_rest = pd.read_json(soh_path + f"df_cal_rest_soh_{str(int(self.early_pred_threshold*100))}.json", lines=True)
        
        # Convert to GPU tensors immediately for numerical data
        print("Converting data to GPU tensors...")
        
        # For total data
        self.df_cal_total_meta = {
            'Cell_id': df_cal_total['Cell_id'].values,
            'Cell_type': df_cal_total['Cell_type'].values,
            'Temperature': df_cal_total['Temperature'].values,
            'SOC': df_cal_total['SOC'].values
        }
        self.df_cal_total_gpu = {
            'Calendar_DateTime': torch.tensor(df_cal_total['Calendar_DateTime(days)'].values, device=self.device, dtype=torch.float32),
            'q_dis_rel': torch.tensor(df_cal_total['q_dis_rel'].values, device=self.device, dtype=torch.float32),
            'Cell_id_indices': torch.tensor([i for i in range(len(df_cal_total))], device=self.device, dtype=torch.long)
        }
        
        # For early data
        self.df_cal_early_meta = {
            'Cell_id': df_cal_early['Cell_id'].values
        }
        self.df_cal_early_gpu = {
            'Calendar_DateTime': torch.tensor(df_cal_early['Calendar_DateTime(days)'].values, device=self.device, dtype=torch.float32),
            'Cell_id_indices': torch.tensor([i for i in range(len(df_cal_early))], device=self.device, dtype=torch.long)
        }
        
        # For rest data
        self.df_cal_rest_meta = {
            'Cell_id': df_cal_rest['Cell_id'].values
        }
        self.df_cal_rest_gpu = {
            'Calendar_DateTime': torch.tensor(df_cal_rest['Calendar_DateTime(days)'].values, device=self.device, dtype=torch.float32),
            'Cell_id_indices': torch.tensor([i for i in range(len(df_cal_rest))], device=self.device, dtype=torch.long)
        }
        
        # Create lookup dictionaries for fast indexing
        self.early_cell_lookup = {cell_id: [] for cell_id in set(df_cal_early['Cell_id'])}
        for i, cell_id in enumerate(df_cal_early['Cell_id']):
            self.early_cell_lookup[cell_id].append(i)
            
        self.rest_cell_lookup = {cell_id: [] for cell_id in set(df_cal_rest['Cell_id'])}
        for i, cell_id in enumerate(df_cal_rest['Cell_id']):
            self.rest_cell_lookup[cell_id].append(i)
            
        self.total_cell_lookup = {cell_id: [] for cell_id in set(df_cal_total['Cell_id'])}
        for i, cell_id in enumerate(df_cal_total['Cell_id']):
            self.total_cell_lookup[cell_id].append(i)
        
        print("Data successfully loaded to GPU")
        if torch.cuda.is_available():
            print(f"GPU memory after data loading: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    def get_cell_data_gpu(self, cell_id, data_type='early'):
        """Extract data for a specific cell_id from GPU tensors"""
        if data_type == 'early':
            if cell_id in self.early_cell_lookup:
                indices = self.early_cell_lookup[cell_id]
                return self.df_cal_early_gpu['Calendar_DateTime'][indices]
            else:
                return torch.tensor([], device=self.device, dtype=torch.float32)
        elif data_type == 'rest':
            if cell_id in self.rest_cell_lookup:
                indices = self.rest_cell_lookup[cell_id]
                return self.df_cal_rest_gpu['Calendar_DateTime'][indices]
            else:
                return torch.tensor([], device=self.device, dtype=torch.float32)
        elif data_type == 'total':
            if cell_id in self.total_cell_lookup:
                indices = self.total_cell_lookup[cell_id]
                return {
                    'Calendar_DateTime': self.df_cal_total_gpu['Calendar_DateTime'][indices],
                    'q_dis_rel': self.df_cal_total_gpu['q_dis_rel'][indices]
                }
            else:
                return {
                    'Calendar_DateTime': torch.tensor([], device=self.device, dtype=torch.float32),
                    'q_dis_rel': torch.tensor([], device=self.device, dtype=torch.float32)
                }

    def get_temperature_for_cells(self, cell_list):
        """Get temperature information for a list of cells"""
        temperatures = []
        for cell_id in cell_list:
            if cell_id in self.total_cell_lookup:
                temp = self.df_cal_total_meta['Temperature'][self.total_cell_lookup[cell_id][0]]
                temperatures.append(temp)
            else:
                temperatures.append(25.0)  # Default temperature if not found
        return torch.tensor(temperatures, device=self.device, dtype=torch.float32)

    def prepare_datasets_pure_gpu(self, batch_size, overlength):
        """PURE GPU PREPROCESSING - All operations with torch tensors on GPU"""
        print("=== PURE GPU PREPROCESSING ===")
        
        number_of_train = len(self.train_set)
        steps_per_epoch = number_of_train // batch_size
        sample_size = batch_size * steps_per_epoch

        # Randomly sample train_set for reproducibility
        random.seed(42)
        self.train_set = random.sample(self.train_set, sample_size)

        # Get input length from first training cell (GPU operation)
        ref_early_data = self.get_cell_data_gpu(self.train_set[0], 'early')
        input_length = len(ref_early_data)

        # Calculate output lengths using GPU tensors
        print("Calculating output lengths on GPU...")
        train_output_lengths = torch.zeros(len(self.train_set), device=self.device, dtype=torch.long)
        for i, cell_id in enumerate(self.train_set):
            rest_data = self.get_cell_data_gpu(cell_id, 'rest')
            train_output_lengths[i] = len(rest_data) + overlength
        output_length = int(torch.max(train_output_lengths).item())

        test_output_lengths = torch.zeros(len(self.test_set), device=self.device, dtype=torch.long)
        for i, cell_id in enumerate(self.test_set):
            rest_data = self.get_cell_data_gpu(cell_id, 'rest')
            test_output_lengths[i] = len(rest_data) + overlength
        test_output_length = int(torch.max(test_output_lengths).item())

        # Pre-allocate GPU tensors (pure GPU memory allocation)
        print("Allocating tensors directly on GPU...")
        x_train = torch.zeros((sample_size, input_length, 1), device=self.device, dtype=torch.float32)
        x_train_not = torch.zeros((sample_size, output_length, 1), device=self.device, dtype=torch.float32)
        y_train = torch.zeros((sample_size, output_length, 1), device=self.device, dtype=torch.float32)

        x_test = torch.zeros((len(self.test_set), input_length, 1), device=self.device, dtype=torch.float32)
        x_test_not = torch.zeros((len(self.test_set), test_output_length, 1), device=self.device, dtype=torch.float32)
        y_test = torch.zeros((len(self.test_set), test_output_length, 1), device=self.device, dtype=torch.float32)

        print("Processing training data with pure GPU operations...")
        # Process each training cell with pure GPU tensor operations
        for i, cell_id in enumerate(self.train_set):
            # Early segment (pure GPU)
            early_series = self.get_cell_data_gpu(cell_id, 'early')
            
            # Pad or trim using GPU operations
            current_length = len(early_series)
            if current_length < input_length:
                diff = input_length - current_length
                if current_length > 0:
                    pad_value = early_series[-1]
                else:
                    pad_value = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                padding = torch.full((diff,), pad_value, device=self.device, dtype=torch.float32)
                early_series = torch.cat([early_series, padding])
            elif current_length > input_length:
                early_series = early_series[:input_length]
            
            x_train[i, :, 0] = early_series

            # Combined output using GPU operations
            rest_series = self.get_cell_data_gpu(cell_id, 'rest')
            
            # Get last overlength values (GPU operation)
            if overlength > 0:
                last_early = x_train[i, -overlength:, 0]
                combined = torch.cat([last_early, rest_series])
            else:
                combined = rest_series
                
            # Adjust to output_length using GPU operations
            combined_length = len(combined)
            if combined_length < output_length:
                diff = output_length - combined_length
                if combined_length > 0:
                    pad_value = combined[-1]
                else:
                    pad_value = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                padding = torch.full((diff,), pad_value, device=self.device, dtype=torch.float32)
                combined = torch.cat([combined, padding])
            elif combined_length > output_length:
                combined = combined[:output_length]
                
            y_train[i, :, 0] = combined

        print("Processing test data with pure GPU operations...")
        # Process test data with pure GPU operations
        for i, cell_id in enumerate(self.test_set):
            # Early segment (pure GPU)
            early_series = self.get_cell_data_gpu(cell_id, 'early')
            
            # Pad or trim using GPU operations
            current_length = len(early_series)
            if current_length < input_length:
                diff = input_length - current_length
                if current_length > 0:
                    pad_value = early_series[-1]
                else:
                    pad_value = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                padding = torch.full((diff,), pad_value, device=self.device, dtype=torch.float32)
                early_series = torch.cat([early_series, padding])
            elif current_length > input_length:
                early_series = early_series[:input_length]
                
            x_test[i, :, 0] = early_series

            # Combined output using GPU operations
            rest_series = self.get_cell_data_gpu(cell_id, 'rest')
            
            if overlength > 0:
                last_early = x_test[i, -overlength:, 0]
                combined = torch.cat([last_early, rest_series])
            else:
                combined = rest_series
                
            # Adjust to test_output_length using GPU operations
            combined_length = len(combined)
            if combined_length < test_output_length:
                diff = test_output_length - combined_length
                if combined_length > 0:
                    pad_value = combined[-1]
                else:
                    pad_value = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                padding = torch.full((diff,), pad_value, device=self.device, dtype=torch.float32)
                combined = torch.cat([combined, padding])
            elif combined_length > test_output_length:
                combined = combined[:test_output_length]
                
            y_test[i, :, 0] = combined

        print("Pure GPU preprocessing completed!")
        if torch.cuda.is_available():
            print(f"GPU memory after pure GPU preprocessing: {torch.cuda.memory_allocated()/1e9:.2f} GB")

        return x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, steps_per_epoch

    def prepare_xx_pure_gpu(self, x_train, x_test, input_length):
        """Pure GPU feature preparation"""
        print("=== PURE GPU FEATURE PREPARATION ===")
        
        # Create tensors directly on GPU using vectorized operations
        xx_train = torch.zeros((x_train.shape[0], input_length, 2), device=self.device, dtype=torch.float32)
        xx_train[:, :, 0] = x_train[:, :, 0]
        xx_train[:, :, 1] = -x_train[:, :, 0]  # Vectorized negation on GPU
            
        xx_test = torch.zeros((x_test.shape[0], input_length, 2), device=self.device, dtype=torch.float32)
        xx_test[:, :, 0] = x_test[:, :, 0]
        xx_test[:, :, 1] = -x_test[:, :, 0]  # Vectorized negation on GPU
        
        print("Pure GPU feature preparation completed!")
        return xx_train, xx_test

    def build_model(self, num_input_features, num_output_features, layers, learning_rate, dropout=0.3):
        # Clear any existing model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Define the model architecture inline
        class Seq2SeqGRU_TempEmbedding(nn.Module):
            def __init__(self, num_input_features, num_output_features, layers, dropout=0.3, l2_reg=1e-6):
                super(Seq2SeqGRU_TempEmbedding, self).__init__()
                
                self.num_layers = len(layers)
                self.hidden_sizes = layers
                self.num_output_features = num_output_features
                self.l2_reg = l2_reg
                self.dropout = nn.Dropout(dropout)

                # Encoder
                self.encoder_cells = nn.ModuleList()
                
                # First layer: just input features
                self.encoder_cells.append(nn.GRUCell(num_input_features, layers[0]))
                
                # Remaining encoder layers
                for i in range(1, len(layers)):
                    self.encoder_cells.append(nn.GRUCell(layers[i-1], layers[i]))
                
                # Decoder - starts with num_output_features, then follows the same layer sizes
                self.decoder_cells = nn.ModuleList()
                input_size = num_output_features
                for hidden_size in layers:
                    self.decoder_cells.append(nn.GRUCell(input_size, hidden_size))
                    input_size = hidden_size
                
                # Cross-attention mechanism (decoder attends to encoder)
                self.attention = nn.MultiheadAttention(
                    embed_dim=layers[-1],  # Use the last layer's hidden size
                    num_heads=4,           # 4 attention heads
                    dropout=dropout,
                    batch_first=True       # Input format: (batch, seq, feature)
                )
                
                # Output layer
                self.output_layer = nn.Linear(layers[-1], num_output_features)

                # Initialize weights
                self.apply(self._init_weights)

            def _init_weights(self, module):
                if isinstance(module, nn.GRUCell):
                    for name, param in module.named_parameters():
                        if 'weight' in name:
                            nn.init.orthogonal_(param)
                        elif 'bias' in name:
                            nn.init.zeros_(param)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight)
                    nn.init.zeros_(module.bias)
                elif isinstance(module, nn.MultiheadAttention):
                    nn.init.xavier_uniform_(module.in_proj_weight)
                    nn.init.zeros_(module.in_proj_bias)
                    nn.init.xavier_uniform_(module.out_proj.weight)
                    nn.init.zeros_(module.out_proj.bias)


            def forward(self, encoder_input, decoder_input, temperature_celsius=None):
                batch_size = encoder_input.size(0)
                encoder_seq_len = encoder_input.size(1)
                decoder_seq_len = decoder_input.size(1)
                
                # Initialize encoder hidden states
                encoder_hidden = [torch.zeros(batch_size, hidden_size, device=encoder_input.device) 
                                 for hidden_size in self.hidden_sizes]
                
                encoder_outputs = []
                
                # Encoder forward pass
                for t in range(encoder_seq_len):
                    x = encoder_input[:, t, :]
                    
                    encoder_hidden[0] = self.encoder_cells[0](x, encoder_hidden[0])
                    x = encoder_hidden[0]
                    
                    # Process through remaining encoder layers
                    for i in range(1, len(self.encoder_cells)):
                        if i < len(self.encoder_cells) - 1:
                            x = self.dropout(x)
                        encoder_hidden[i] = self.encoder_cells[i](x, encoder_hidden[i])
                        x = encoder_hidden[i]

                    encoder_outputs.append(x)
                
                # Stack encoder outputs
                encoder_outputs = torch.stack(encoder_outputs, dim=1)  # (batch, seq_len, hidden_size)

                # Use encoder final states as decoder initial states
                decoder_hidden = [h.clone() for h in encoder_hidden]
                
                # Decoder forward pass - WITH ATTENTION
                decoder_outputs = []
                for t in range(decoder_seq_len):
                    x = decoder_input[:, t, :]
                    for i, cell in enumerate(self.decoder_cells):
                        decoder_hidden[i] = cell(x, decoder_hidden[i])
                        if i < len(self.decoder_cells) - 1:
                            x = self.dropout(decoder_hidden[i])
                        else:
                            x = decoder_hidden[i]

                    # Apply cross-attention (decoder attends to encoder)
                    query = x.unsqueeze(1)  # (batch, 1, hidden_size)
                    attn_output, _ = self.attention(query, encoder_outputs, encoder_outputs)
                    attn_output = attn_output.squeeze(1)  # (batch, hidden_size)
                    
                    # Add attention output to decoder hidden state (no layer norm)
                    x = x + attn_output
                    
                    output = self.output_layer(x)
                    decoder_outputs.append(output.unsqueeze(1))
                
                return torch.cat(decoder_outputs, dim=1)
            
            def encode(self, encoder_input, temperature_celsius=None):
                """Encode input sequence and return final hidden states"""
                batch_size = encoder_input.size(0)
                encoder_seq_len = encoder_input.size(1)
                
                # Initialize encoder hidden states
                encoder_hidden = [torch.zeros(batch_size, hidden_size, device=encoder_input.device) 
                                 for hidden_size in self.hidden_sizes]
                
                encoder_outputs = []
                
                # Encoder forward pass
                for t in range(encoder_seq_len):
                    x = encoder_input[:, t, :]
                    
                    encoder_hidden[0] = self.encoder_cells[0](x, encoder_hidden[0])
                    x = encoder_hidden[0]
                    
                    # Process through remaining encoder layers
                    for i in range(1, len(self.encoder_cells)):
                        encoder_hidden[i] = self.encoder_cells[i](x, encoder_hidden[i])
                        x = encoder_hidden[i]
                    
                    encoder_outputs.append(x)

                # Stack encoder outputs
                encoder_outputs = torch.stack(encoder_outputs, dim=1)
                
                return encoder_hidden, encoder_outputs
            
            def decode_step(self, decoder_input, hidden_states, encoder_outputs):
                """Single decoding step - WITH ATTENTION"""
                x = decoder_input
                new_hidden = []
                for i, cell in enumerate(self.decoder_cells):
                    hidden_states[i] = cell(x, hidden_states[i])
                    new_hidden.append(hidden_states[i])
                    x = hidden_states[i]

                # Apply cross-attention in decode step
                query = x.unsqueeze(1)  # (batch, 1, hidden_size)
                attn_output, _ = self.attention(query, encoder_outputs, encoder_outputs)
                attn_output = attn_output.squeeze(1)  # (batch, hidden_size)
                
                # Add attention output (no layer norm)
                x = x + attn_output
                
                output = self.output_layer(x)
                return output, new_hidden
            
            def l2_loss(self):
                """Calculate L2 regularization loss"""
                l2_loss = 0
                for name, param in self.named_parameters():
                    if ('encoder_cells' in name or 'decoder_cells' in name or 'output_layer' in name or 
                        'attention' in name):
                        l2_loss += torch.sum(param ** 2)
                return self.l2_reg * l2_loss
        
        # Create model instance
        self.model = Seq2SeqGRU_TempEmbedding(num_input_features, num_output_features, layers, dropout=dropout, l2_reg=1e-2)
        self.model = self.model.to(self.device)
        
        # Create optimizer with exponential decay scheduler
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.9)
        
        print(f"Model created and moved to {self.device}")
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model has {total_params:,} parameters")
        
        return self.model, None, None, None, None, None

    def train_model_optimized_gpu(self, model, x_train, y_train, x_train_not, x_test, y_test, x_test_not, epochs, batch_size):
        """OPTIMIZED GPU TRAINING with Physics-Informed Loss"""
        print("=== OPTIMIZED GPU TRAINING WITH PHYSICS-INFORMED LOSS ===")
        print(f"Training on device: {self.device}")
        print(f"Requested batch size: {batch_size}")
        print(f"Training data shape: {x_train.shape}")
        
        # OPTIMIZATION 1: Ensure minimum batch size for GPU efficiency
        min_batch_size = 16  # Minimum for good GPU utilization
        effective_batch_size = max(batch_size, min_batch_size)
        
        # OPTIMIZATION 2: Cap batch size to available data
        max_possible_batch = min(x_train.shape[0], 64)  # Don't exceed data size or reasonable max
        effective_batch_size = min(effective_batch_size, max_possible_batch)
        
        if effective_batch_size != batch_size:
            print(f"Adjusted batch size from {batch_size} to {effective_batch_size} for GPU efficiency")
        
        # OPTIMIZATION 3: Ensure all tensors are on GPU and verify
        def ensure_gpu_tensor(tensor, name):
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.tensor(tensor, device=self.device, dtype=torch.float32)
                print(f"Converted {name} to GPU tensor")
            elif tensor.device != self.device:
                tensor = tensor.to(self.device)
                print(f"Moved {name} to GPU")
            return tensor
        
        x_train = ensure_gpu_tensor(x_train, "x_train")
        y_train = ensure_gpu_tensor(y_train, "y_train")
        x_train_not = ensure_gpu_tensor(x_train_not, "x_train_not")
        x_test = ensure_gpu_tensor(x_test, "x_test")
        y_test = ensure_gpu_tensor(y_test, "y_test")
        x_test_not = ensure_gpu_tensor(x_test_not, "x_test_not")
        
        print(f"All tensors confirmed on: {x_train.device}")
        
        if torch.cuda.is_available():
            print(f"GPU memory after tensor setup: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        
        # Prepare temperature information for training and testing
        train_temperatures = self.get_temperature_for_cells(self.train_set[:x_train.shape[0]])
        test_temperatures = self.get_temperature_for_cells(self.test_set[:x_test.shape[0]])
        
        print(f"Temperature range - Train: {train_temperatures.min().item():.1f}°C to {train_temperatures.max().item():.1f}°C")
        print(f"Temperature range - Test: {test_temperatures.min().item():.1f}°C to {test_temperatures.max().item():.1f}°C")
        
        # OPTIMIZATION 4: Optimized data loaders with temperature
        train_dataset = TensorDataset(x_train, x_train_not, y_train, train_temperatures)
        test_dataset = TensorDataset(x_test, x_test_not, y_test, test_temperatures)
        
        # Use optimized data loader settings
        train_loader = DataLoader(
            train_dataset, 
            batch_size=effective_batch_size, 
            shuffle=True, 
            pin_memory=False,  # Data already on GPU
            num_workers=0,     # Avoid CPU-GPU transfers
            drop_last=False    # Use all data
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=effective_batch_size, 
            shuffle=False, 
            pin_memory=False, 
            num_workers=0,
            drop_last=False
        )
        
        print(f"Created data loaders with batch size: {effective_batch_size}")
        print(f"Training batches: {len(train_loader)}, Test batches: {len(test_loader)}")
        
        criterion = PhysicsInformedLoss(mse_weight=1.0, physics_weight=0.1, monotonic_weight=0.05)
        
        history = {'loss': [], 'val_loss': [], 'mse_loss': [], 'physics_loss': [], 'monotonic_loss': []}
        best_val_loss = float('inf')
        patience = 80
        patience_counter = 0
        best_model_state = None
        
        #Training loop with physics-informed loss
        print("Starting physics-informed training loop...")
        training_start = time.time()
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_mse = 0.0
            train_physics = 0.0
            train_monotonic = 0.0
            train_batches = 0
            
            epoch_start = time.time()
            
            for batch_idx, (encoder_input, decoder_input, target, batch_temperatures) in enumerate(train_loader):
                # Monitor first batch of first epoch
                if batch_idx == 0 and epoch == 0:
                    print(f"First batch size: {encoder_input.shape[0]}")
                    print(f"First batch data on device: {encoder_input.device}")
                    print(f"First batch temperatures: {batch_temperatures[:5].cpu().numpy()}")
                    if torch.cuda.is_available():
                        print(f"GPU memory during first batch: {torch.cuda.memory_allocated()/1e9:.2f} GB")
                
                self.optimizer.zero_grad()
                
                # Forward pass WITH temperature information
                output = self.model(encoder_input, decoder_input, temperature_celsius=batch_temperatures)
                
                # Physics-informed loss
                loss, loss_components = criterion(output, target, batch_temperatures)
                total_loss = loss + self.model.l2_loss()
                
                # Backward pass
                total_loss.backward()
                self.optimizer.step()
                
                train_loss += total_loss.item()
                train_mse += loss_components['mse']
                train_physics += loss_components['physics']
                train_monotonic += loss_components['monotonic']
                train_batches += 1
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for encoder_input, decoder_input, target, batch_temperatures in test_loader:
                    output = self.model(encoder_input, decoder_input, temperature_celsius=batch_temperatures)
                    loss, _ = criterion(output, target, batch_temperatures)
                    total_loss = loss + self.model.l2_loss()
                    val_loss += total_loss.item()
                    val_batches += 1
            
            # Record metrics
            avg_train_loss = train_loss / train_batches if train_batches > 0 else 0
            avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
            avg_train_mse = train_mse / train_batches if train_batches > 0 else 0
            avg_train_physics = train_physics / train_batches if train_batches > 0 else 0
            avg_train_monotonic = train_monotonic / train_batches if train_batches > 0 else 0
            
            history['loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['mse_loss'].append(avg_train_mse)
            history['physics_loss'].append(avg_train_physics)
            history['monotonic_loss'].append(avg_train_monotonic)
            
            epoch_time = time.time() - epoch_start
            
            # Print progress with detailed loss components
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Total Loss: {avg_train_loss:.4f}, MSE: {avg_train_mse:.4f}, "
                      f"Physics: {avg_train_physics:.4f}, Monotonic: {avg_train_monotonic:.4f}, "
                      f"Val: {avg_val_loss:.4f}, Time: {epoch_time:.2f}s")
                if torch.cuda.is_available():
                    print(f"  GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")
            
            # Early stopping based on validation loss
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # Update learning rate
            total_steps = (epoch + 1) * train_batches
            if total_steps % 10000 == 0:
                self.scheduler.step()
        
        training_time = time.time() - training_start
        print(f"Physics-informed training completed in {training_time:.2f} seconds")
        
        # Restore best weights
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        if torch.cuda.is_available():
            print(f"Final GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        
        return history

    def plot_loss(self, history):
        """Enhanced loss plotting with physics components"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Total loss
        axes[0, 0].plot(history['loss'], 'o-', label='Train Total')
        axes[0, 0].plot(history['val_loss'], 'o-', label='Val Total')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # MSE loss
        axes[0, 1].plot(history['mse_loss'], 'o-', color='green')
        axes[0, 1].set_title('MSE Loss Component')
        axes[0, 1].set_ylabel('MSE Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].grid(True)
        
        # Physics loss
        axes[1, 0].plot(history['physics_loss'], 'o-', color='red')
        axes[1, 0].set_title('Physics Loss Component')
        axes[1, 0].set_ylabel('Physics Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].grid(True)
        
        # Monotonic loss
        axes[1, 1].plot(history['monotonic_loss'], 'o-', color='orange')
        axes[1, 1].set_title('Monotonic Loss Component')
        axes[1, 1].set_ylabel('Monotonic Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].grid(True)
        
        plt.suptitle('Physics-Informed Loss Components', fontsize=16)
        plt.tight_layout()
        plt.show()

    def build_inference_models(self, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense, layers):
        return None, None

    def predict_gpu(self, x, encoder_predict_model, decoder_predict_model, num_steps_to_predict, batch_size, temperatures=None):
        """Optimized GPU prediction WITH temperature information - NO ATTENTION"""
        self.model.eval()
        
        with torch.no_grad():
            # Ensure data is on GPU
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, device=self.device, dtype=torch.float32)
            elif x.device != self.device:
                x = x.to(self.device)
                
            batch_size_actual = x.size(0)
            
            # Use reasonable batch size for prediction
            pred_batch_size = min(max(batch_size, 16), batch_size_actual)
            
            # Process in batches for memory efficiency
            all_predictions = []
            
            for i in range(0, batch_size_actual, pred_batch_size):
                end_idx = min(i + pred_batch_size, batch_size_actual)
                batch_x = x[i:end_idx]
                
                # Get temperature for this batch
                if temperatures is not None:
                    batch_temps = temperatures[i:end_idx]
                else:
                    batch_temps = None
                
                # Encode returns hidden states and encoder outputs
                hidden_states, encoder_outputs = self.model.encode(batch_x, batch_temps)
                
                # Generate predictions step by step
                y_predicted = []
                decoder_input = torch.zeros(batch_x.size(0), self.model.num_output_features, device=self.device)
                
                for _ in range(num_steps_to_predict):
                    # Pass encoder outputs to decode_step for attention
                    output, hidden_states = self.model.decode_step(
                        decoder_input, hidden_states, encoder_outputs
                    )
                    y_predicted.append(output.unsqueeze(1))
                    decoder_input = output
                
                batch_result = torch.cat(y_predicted, dim=1)
                all_predictions.append(batch_result)
            
            result = torch.cat(all_predictions, dim=0)
            return result

    def calculate_pred_gpu(self, x_test, y_test, encoder_predict_model, decoder_predict_model, batch_size):
        if isinstance(x_test, torch.Tensor):
            numberoftest, input_length, _ = x_test.shape
        else:
            numberoftest, input_length, _ = x_test.shape
            
        if isinstance(y_test, torch.Tensor):
            _, output_length, _ = y_test.shape
        else:
            _, output_length, _ = y_test.shape

        num_steps_to_predict = output_length

        # Prepare xx_test on GPU if needed
        if isinstance(x_test, torch.Tensor) and x_test.device == self.device:
            if x_test.shape[2] == 1:
                xx_test = torch.zeros((numberoftest, input_length, 2), device=self.device, dtype=torch.float32)
                xx_test[:, :, 0] = x_test[:, :, 0]
                xx_test[:, :, 1] = -x_test[:, :, 0]
            else:
                xx_test = x_test
        else:
            # Convert to GPU tensor
            if not isinstance(x_test, torch.Tensor):
                x_test = torch.tensor(x_test, device=self.device, dtype=torch.float32)
            else:
                x_test = x_test.to(self.device)
                
            if x_test.shape[2] == 1:
                xx_test = torch.zeros((numberoftest, input_length, 2), device=self.device, dtype=torch.float32)
                xx_test[:, :, 0] = x_test[:, :, 0]
                xx_test[:, :, 1] = -x_test[:, :, 0]
            else:
                xx_test = x_test

        # Get temperature information for test set
        test_temperatures = self.get_temperature_for_cells(self.test_set[:numberoftest])

        print(f"Prediction input shape: {xx_test.shape}, device: {xx_test.device}")
        print(f"Test temperature range: {test_temperatures.min().item():.1f}°C to {test_temperatures.max().item():.1f}°C")

        y_test_predicted = self.predict_gpu(xx_test, encoder_predict_model, decoder_predict_model, 
                                          num_steps_to_predict, batch_size, temperatures=test_temperatures)
        
        # Reshape to match expected output format
        y_test_predicted = y_test_predicted.view(numberoftest, output_length, 1)

        print(f"Physics-informed prediction completed (with attention, no layernorm, no temp embedding), output shape: {y_test_predicted.shape}")
        return y_test_predicted

    def process_results_gpu(self, x_test, y_test, y_test_predicted, savefilename, overlength=2, test_or_train=""):
        """Process results - only convert to CPU for final output"""
        if test_or_train == "test":
            test_set = self.test_set
        elif test_or_train == "train":
            test_set = self.train_set
        else:
            test_set = self.test_set

        rmse_y = [None] * len(test_set)
        df_cal_new = pd.DataFrame()

        # Convert GPU tensors to numpy only when needed for pandas operations
        x_test_cpu = x_test.cpu().numpy() if isinstance(x_test, torch.Tensor) else x_test
        y_test_cpu = y_test.cpu().numpy() if isinstance(y_test, torch.Tensor) else y_test
        y_test_predicted_cpu = y_test_predicted.cpu().numpy() if isinstance(y_test_predicted, torch.Tensor) else y_test_predicted

        for index, cell_id in enumerate(test_set):
            # Skip if index exceeds data bounds
            if index >= len(x_test_cpu):
                print(f"Warning: Index {index} exceeds data bounds for cell {cell_id}")
                continue
                
            # Get metadata for this cell - with error handling
            try:
                total_data = self.get_cell_data_gpu(cell_id, 'total')
                
                # Check if we have valid data
                if len(total_data['Calendar_DateTime']) == 0:
                    print(f"Warning: No data found for cell {cell_id}")
                    continue
                
                # Get metadata with bounds checking
                if cell_id not in self.total_cell_lookup or len(self.total_cell_lookup[cell_id]) == 0:
                    print(f"Warning: No metadata found for cell {cell_id}")
                    continue
                    
                meta_index = self.total_cell_lookup[cell_id][0]
                
                df_cal_single = pd.DataFrame({
                    'Cell_id': [cell_id] * len(total_data['Calendar_DateTime']),
                    'Calendar_DateTime(days)': total_data['Calendar_DateTime'].cpu().numpy(),
                    'q_dis_rel': total_data['q_dis_rel'].cpu().numpy(),
                    'Cell_type': [self.df_cal_total_meta['Cell_type'][meta_index]] * len(total_data['Calendar_DateTime']),
                    'Temperature': [self.df_cal_total_meta['Temperature'][meta_index]] * len(total_data['Calendar_DateTime']),
                    'SOC': [self.df_cal_total_meta['SOC'][meta_index]] * len(total_data['Calendar_DateTime'])
                })
                
                calendar_week_pred = np.concatenate((x_test_cpu[index, :, :], y_test_predicted_cpu[index, overlength:, :]), axis=0)
                df_cal_single["Calendar_DateTime(days)_pred"] = calendar_week_pred
                df_cal_single["q_dis_rel_pred"] = np.interp(df_cal_single["Calendar_DateTime(days)"].values,
                                                            calendar_week_pred.reshape(-1,),
                                                            df_cal_single["q_dis_rel"].values, right=np.nan)
                df_cal_new = pd.concat([df_cal_new, df_cal_single], ignore_index=True)
                
            except Exception as e:
                print(f"Error processing cell {cell_id}: {e}")
                continue

        # Select less than 10 random examples to plot
        valid_test_set = [cell for cell in test_set if cell in self.total_cell_lookup]
        test_subset = random.sample(valid_test_set, min(10, len(valid_test_set)))

        for plot_idx, cell_id in enumerate(test_subset):
            try:
                cell_index = test_set.index(cell_id)
                
                # Skip if index exceeds bounds
                if cell_index >= len(x_test_cpu):
                    continue
                    
                total_data = self.get_cell_data_gpu(cell_id, 'total')
                
                # Get cell info with error handling
                if cell_id in self.total_cell_lookup and len(self.total_cell_lookup[cell_id]) > 0:
                    meta_index = self.total_cell_lookup[cell_id][0]
                    cell_type = self.df_cal_total_meta['Cell_type'][meta_index]
                    temperature = self.df_cal_total_meta['Temperature'][meta_index]
                    soc = self.df_cal_total_meta['SOC'][meta_index]
                else:
                    cell_type = "Unknown"
                    temperature = 25.0
                    soc = "Unknown"
                
                rmse_y[plot_idx] = np.sqrt(np.mean((y_test_cpu[cell_index, :, :] - y_test_predicted_cpu[cell_index, :, :])**2))
                legend_title = f"{cell_id} {cell_type} {temperature}°C {soc} RMSE {round(rmse_y[plot_idx], 2)} Weeks (Physics-Informed With Attention No LayerNorm No TempEmbed)"
                plot_prediction(x_test_cpu[cell_index, :, :], y_test_cpu[cell_index, overlength:, :], 
                              y_test_predicted_cpu[cell_index, overlength:, :], title_info=legend_title + " " + savefilename)
            except Exception as e:
                print(f"Error plotting cell {cell_id}: {e}")
                continue

        # Generate filename and save
        timestamp = int(time.time())
        filename = f"../Training_Data/pred_and_fit/df_cal_{savefilename}_physics_informed_with_attention_no_layernorm_no_tempembed_{timestamp}.json"
        df_cal_new.to_json(filename, orient='records', lines=True)

        return filename


# Example usage:
if __name__ == "__main__":
    battery_model = BatteryModel()
    x_train, y_train, x_train_not, x_test, y_test, x_test_not, input_length, output_length, steps_per_epoch = battery_model.prepare_datasets_pure_gpu(batch_size=32, overlength=2)
    xx_train, xx_test = battery_model.prepare_xx_pure_gpu(x_train, x_test, input_length)
    
    # Build model
    model, encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense = battery_model.build_model(num_input_features=2, num_output_features=1, layers=[64, 64], learning_rate=0.01)
    
    # Train with physics-informed loss
    history = battery_model.train_model_optimized_gpu(model, xx_train, y_train, x_train_not, xx_test, y_test, x_test_not, epochs=50, batch_size=32)
    battery_model.plot_loss(history)
    
    # For inference with temperature
    encoder_predict_model, decoder_predict_model = battery_model.build_inference_models(encoder_inputs, encoder_states, decoder_inputs, decoder, decoder_dense, layers=[64, 64])
    y_test_predicted = battery_model.calculate_pred_gpu(xx_test, y_test, encoder_predict_model, decoder_predict_model, batch_size=32)