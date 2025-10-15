#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LSTM model definition for temperature/salinity change prediction
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """PyTorch LSTM model - predict temperature/salinity changes"""

    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.2):
        """
        Initialize LSTM model

        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True, dropout=dropout)
        self.lstm2 = nn.LSTM(hidden_size, 32, batch_first=True, dropout=dropout)

        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, 1)  # Output temperature/salinity change
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        lstm_out, _ = self.lstm1(x)
        lstm_out = self.dropout(lstm_out)

        lstm_out, _ = self.lstm2(lstm_out)
        lstm_out = self.dropout(lstm_out)

        lstm_out = lstm_out[:, -1, :]

        out = self.relu(self.fc1(lstm_out))
        out = self.dropout(out)
        out = self.fc2(out)

        return out
