# models/transformer_eeg.py
import torch
import torch.nn as nn
from transformers import TimeSeriesTransformerConfig, TimeSeriesTransformerModel
from pathlib import Path

class EEGTransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        config = TimeSeriesTransformerConfig(
            prediction_length=1, context_length=64, input_size=4,
            d_model=64, encoder_layers=4, encoder_attention_heads=8,
            dropout=0.1, scaling="std", lags_sequence=[0], num_time_features=0
        )
        self.transformer = TimeSeriesTransformerModel(config)

    def forward(self, x):
        mask = torch.ones(x.shape[0], 64, 4, device=x.device)
        time_feat = torch.zeros(x.shape[0], 64, 0, device=x.device)
        out = self.transformer(past_values=x, past_time_features=time_feat, past_observed_mask=mask)
        return out.last_hidden_state.mean(dim=1)

class EEGTransformerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EEGTransformerEncoder()
        self.head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)

    def load_encoder(self, path):
        state_dict = torch.load(path, map_location="cpu")
        self.encoder.load_state_dict(state_dict)