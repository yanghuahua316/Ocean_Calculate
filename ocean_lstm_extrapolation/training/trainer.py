#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model training utilities
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error

from models.lstm_model import LSTMModel


class Trainer:
    """Train LSTM models for temperature/salinity change prediction"""

    @staticmethod
    def train_change_prediction_model(data_type, training_data, scalers, device, multi_gpu, config):
        """
        Train temperature/salinity change prediction model

        Args:
            data_type: 'temperature' or 'salinity'
            training_data: Training data dictionary
            scalers: ScalerManager object
            device: torch device
            multi_gpu: Boolean for multi-GPU
            config: Config object

        Returns:
            model: Trained model
            history: Training history
        """
        print(f"\n=== Training {data_type} change prediction model ===")

        if data_type == 'temperature':
            X_data, y_data, X_depths, y_depths = training_data['temp']
            base_scaler = scalers.unified_temp_scaler
            change_scaler = scalers.temp_change_scaler
        else:
            X_data, y_data, X_depths, y_depths = training_data['salt']
            base_scaler = scalers.unified_salt_scaler
            change_scaler = scalers.salt_change_scaler

        print(f"{data_type} change prediction training data shape: X={X_data.shape}, y={y_data.shape}")

        # Normalize inputs
        X_scaled = base_scaler.transform(X_data.reshape(-1, 1)).reshape(X_data.shape)
        y_scaled = change_scaler.transform(y_data.reshape(-1, 1)).ravel()
        X_depths_scaled = scalers.unified_depth_scaler.transform(X_depths.reshape(-1, 1)).reshape(X_depths.shape)

        # Combine features
        X_combined = np.stack([X_scaled, X_depths_scaled], axis=-1)

        # Train-validation split
        split_idx = int(config.TRAIN_SPLIT * len(X_combined))
        X_train, X_val = X_combined[:split_idx], X_combined[split_idx:]
        y_train, y_val = y_scaled[:split_idx], y_scaled[split_idx:]

        print(f"{data_type} Training set size: {len(X_train)}, Validation set size: {len(X_val)}")

        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train).to(device)
        y_train_tensor = torch.FloatTensor(y_train).to(device)
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        y_val_tensor = torch.FloatTensor(y_val).to(device)

        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)

        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

        # Create model
        model = LSTMModel(input_size=config.INPUT_SIZE, hidden_size=config.HIDDEN_SIZE,
                         num_layers=config.NUM_LAYERS, dropout=config.DROPOUT)
        model = model.to(device)

        if multi_gpu:
            model = nn.DataParallel(model)

        # Define loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)

        # Training loop
        print("Starting model training...")
        best_val_loss = float('inf')
        patience_counter = 0

        train_losses = []
        val_losses = []

        for epoch in range(config.NUM_EPOCHS):
            model.train()
            train_loss = 0.0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    val_loss += loss.item()

            val_loss /= len(val_loader)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                print(f'Epoch [{epoch+1}/{config.NUM_EPOCHS}], Training loss: {train_loss:.6f}, Validation loss: {val_loss:.6f}')

            if patience_counter >= config.PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

        model.load_state_dict(best_model_state)

        # Evaluate model
        model.eval()
        with torch.no_grad():
            val_predictions = model(X_val_tensor).cpu().numpy().squeeze()

        # Inverse normalization
        y_pred_original = change_scaler.inverse_transform(val_predictions.reshape(-1, 1)).ravel()
        y_val_original = change_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()

        mse = mean_squared_error(y_val_original, y_pred_original)
        mae = mean_absolute_error(y_val_original, y_pred_original)

        print(f"\n{data_type} change prediction model training completed!")
        print(f"Validation MSE: {mse:.8f}")
        print(f"Validation MAE: {mae:.8f}")
        print(f"Final training loss: {train_losses[-1]:.6f}")
        print(f"Best validation loss: {best_val_loss:.6f}")

        history = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'final_train_loss': train_losses[-1],
            'best_val_loss': best_val_loss,
            'total_epochs': len(train_losses),
            'data_type': f"{data_type}_change"
        }

        return model, history
