"""Multi-Modal RLSTM-XLSTM Deep Autoencoder matching Section III and Fig. 1."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import ModelConfig


class ResidualLSTMBlock(nn.Module):
    """Stacked LSTM layers with learnable skip connections and Layer Normalization."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.skip_projs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            in_dim = input_dim if layer_idx == 0 else hidden_size
            self.layers.append(nn.LSTMCell(in_dim, hidden_size))
            self.skip_projs.append(nn.Linear(in_dim, hidden_size, bias=False))
            self.norms.append(nn.LayerNorm(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process sequence `(batch, seq_len, input_dim)` -> `(batch, seq_len, hidden_size)`."""
        seq_input = x
        batch_size, seq_len, _ = seq_input.shape

        for lstm_cell, skip_proj, norm in zip(self.layers, self.skip_projs, self.norms):
            h = seq_input.new_zeros(batch_size, lstm_cell.hidden_size)
            c = seq_input.new_zeros(batch_size, lstm_cell.hidden_size)
            step_outputs = []

            for t in range(seq_len):
                x_t = seq_input[:, t, :]
                h, c = lstm_cell(x_t, (h, c))
                # Residual skip connection + LayerNorm as shown in Fig. 1
                out_t = norm(h + skip_proj(x_t))
                step_outputs.append(out_t)

            seq_input = torch.stack(step_outputs, dim=1)

        return seq_input


class ExtendedLSTMCell(nn.Module):
    """LSTM cell with an exponential scaling term in the forget gate: f_exp = sigma * exp(alpha)."""

    def __init__(self, input_dim: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.gates_proj = nn.Linear(input_dim + hidden_size, 4 * hidden_size)
        # Learnable exponential scaling parameter alpha (initialized near 0 => exp(0)=1)
        self.alpha = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        combined = torch.cat([x_t, h_prev], dim=-1)
        i_raw, f_raw, g_raw, o_raw = self.gates_proj(combined).chunk(4, dim=-1)

        i_t = torch.sigmoid(i_raw)
        # Clamping alpha stabilizes exp(alpha) against numerical overflow while allowing >1 scaling
        f_exp = torch.sigmoid(f_raw) * torch.exp(torch.clamp(self.alpha, min=-5.0, max=3.0))
        g_t = torch.tanh(g_raw)
        o_t = torch.sigmoid(o_raw)

        c_t = f_exp * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class ExtendedLSTMBlock(nn.Module):
    """Stacked Extended LSTM (XLSTM) layers."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ExtendedLSTMCell(input_dim if idx == 0 else hidden_size, hidden_size)
                for idx in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process sequence `(batch, seq_len, input_dim)` -> `(batch, seq_len, hidden_size)`."""
        seq_input = x
        batch_size, seq_len, _ = seq_input.shape

        for cell in self.layers:
            h = seq_input.new_zeros(batch_size, cell.hidden_size)
            c = seq_input.new_zeros(batch_size, cell.hidden_size)
            step_outputs = []

            for t in range(seq_len):
                h, c = cell(seq_input[:, t, :], (h, c))
                step_outputs.append(h)

            seq_input = torch.stack(step_outputs, dim=1)

        return seq_input


class MultiModalAutoencoder(nn.Module):
    """Dual-branch Autoencoder combining Static FFN and Dynamic RLSTM-XLSTM."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size

        # 1) Static Encoder Branch: 27 -> 128 -> 64 with ReLU + Dropout(0.3)
        self.static_encoder = nn.Sequential(
            nn.Linear(config.static_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, h),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        # 2) Dynamic Encoder Branch: RLSTM -> XLSTM (or RLSTM -> RLSTM for Version 6 ablation)
        self.dyn_enc_rlstm = ResidualLSTMBlock(
            input_dim=config.dynamic_dim,
            hidden_size=h,
            num_layers=config.num_recurrent_layers,
        )
        second_block_cls = ExtendedLSTMBlock if config.use_xlstm else ResidualLSTMBlock
        self.dyn_enc_second = second_block_cls(
            input_dim=h,
            hidden_size=h,
            num_layers=config.num_recurrent_layers,
        )

        # Fusion & Bottleneck: 128 -> 64 -> 30
        self.fusion_encoder = nn.Sequential(
            nn.Linear(2 * h, h),
            nn.ReLU(),
            nn.Linear(h, config.embedding_dim),
        )

        # Decoder Expansion: 30 -> 64 -> 128
        self.decoder_expand = nn.Sequential(
            nn.Linear(config.embedding_dim, h),
            nn.ReLU(),
            nn.Linear(h, 2 * h),
            nn.ReLU(),
        )

        # Static Decoder: 64 -> 128 -> 27
        self.static_decoder = nn.Sequential(
            nn.Linear(h, 128),
            nn.ReLU(),
            nn.Linear(128, config.static_dim),
        )

        # Dynamic Decoder: XLSTM -> RLSTM -> Linear(64 -> 45)
        self.dyn_dec_first = second_block_cls(
            input_dim=h,
            hidden_size=h,
            num_layers=config.num_recurrent_layers,
        )
        self.dyn_dec_rlstm = ResidualLSTMBlock(
            input_dim=h,
            hidden_size=h,
            num_layers=config.num_recurrent_layers,
        )
        self.dyn_dec_proj = nn.Linear(h, config.dynamic_dim)

    def encode(self, x_static: torch.Tensor, x_dynamic: torch.Tensor) -> torch.Tensor:
        """Encode static `(B, 27)` and dynamic `(B, 10, 45)` inputs into `z` `(B, 30)`."""
        f_static = self.static_encoder(x_static)
        dyn_seq = self.dyn_enc_rlstm(x_dynamic)
        dyn_seq = self.dyn_enc_second(dyn_seq)
        f_dynamic = dyn_seq[:, -1, :]  # Final hidden state h[-1] of shape (B, 64)

        f_fusion = torch.cat([f_static, f_dynamic], dim=-1)  # (B, 128)
        return self.fusion_encoder(f_fusion)

    def decode(
        self, z: torch.Tensor, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct static `(B, 27)` and dynamic `(B, seq_len, 45)` tensors from `z`."""
        expanded = self.decoder_expand(z)
        dec_static, dec_dynamic = torch.chunk(expanded, chunks=2, dim=-1)

        x_static_hat = self.static_decoder(dec_static)

        dyn_seq = dec_dynamic.unsqueeze(1).expand(-1, seq_len, -1)
        dyn_seq = self.dyn_dec_first(dyn_seq)
        dyn_seq = self.dyn_dec_rlstm(dyn_seq)
        x_dynamic_hat = self.dyn_dec_proj(dyn_seq)
        return x_static_hat, x_dynamic_hat

    def forward(
        self, x_static: torch.Tensor, x_dynamic: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z, x_static_hat, x_dynamic_hat)`."""
        z = self.encode(x_static, x_dynamic)
        x_static_hat, x_dynamic_hat = self.decode(z, seq_len=x_dynamic.size(1))
        return z, x_static_hat, x_dynamic_hat

    @staticmethod
    def per_sample_mse(
        x_static: torch.Tensor,
        x_dynamic: torch.Tensor,
        x_static_hat: torch.Tensor,
        x_dynamic_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-flow MSE across static and dynamic modalities (Equation 4)."""
        static_sq = (x_static - x_static_hat).pow(2)
        dynamic_sq = (x_dynamic - x_dynamic_hat).pow(2).flatten(start_dim=1)
        all_sq = torch.cat([static_sq, dynamic_sq], dim=1)
        return all_sq.mean(dim=1)
