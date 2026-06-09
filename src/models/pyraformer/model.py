"""
Pyraformer: Low-complexity Pyramidal Attention for Long-range Time Series Modeling and Forecasting.

Main model implementation combining encoder-decoder architecture with pyramidal attention.

Reference: https://github.com/ant-research/Pyraformer (ICLR 2022)
Paper: Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and Forecasting
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from ...interfaces.base_model import BaseTransformerModel
from .config import PyraformerConfig
from .embed import DataEmbedding, CustomEmbedding, PositionalEmbedding
from .encoder import (
    EncoderLayer, DecoderLayer, Bottleneck_Construct,
    get_mask, refer_points, PyramidalAttention
)


class Encoder(nn.Module):
    """Pyraformer Encoder with pyramidal attention."""
    
    def __init__(self, config: PyraformerConfig):
        """
        Args:
            config: PyraformerConfig instance
        """
        super().__init__()
        
        self.d_model = config.d_model
        self.window_size = config.window_size
        self.decoder_type = config.decoder_type
        
        # Create encoder mask and size info
        # Use seq_len for both decoder types — conv_layers processes seq_len tokens
        self.mask, self.all_size = get_mask(
            config.seq_len, config.window_size, config.inner_size, 'cpu'
        )
        
        self.indexes = refer_points(self.all_size, config.window_size, 'cpu')
        
        # Create embeddings
        if config.embed_type == 'CustomEmbedding':
            self.embedding = CustomEmbedding(
                config.enc_in, config.d_model, config.covariate_size,
                config.seq_num, config.dropout
            )
        else:
            self.embedding = DataEmbedding(
                config.enc_in, config.d_model, config.dropout
            )
        
        # Multi-scale convolution module
        self.conv_layers = Bottleneck_Construct(
            config.d_model, config.window_size, config.d_bottleneck
        )
        
        # Encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                config.d_model, config.d_inner, config.n_head,
                config.d_k, config.d_v, dropout=config.dropout,
                normalize_before=config.norm_first,
                mask=None,  # Will set per-batch
                all_sizes=self.all_size,
                indexes=self.indexes
            )
            for _ in range(config.n_layer)
        ])
    
    def forward(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_enc: Encoder input (batch, seq_len, enc_in)
            x_mark_enc: Encoder time marks (batch, seq_len, num_features)
            
        Returns:
            Encoder output (batch, seq_len or processed_size, d_model)
        """
        # Embedding
        seq_enc = self.embedding(x_enc, x_mark_enc)

        # Build multi-scale pyramid representation
        seq_enc = self.conv_layers(seq_enc)  # (B, total_pyramid_len, d_model)

        # Apply PAM in every encoder layer; only use mask if sizes match
        mask = self.mask.unsqueeze(0).to(seq_enc.device)  # (1, total_len, total_len)
        if mask.size(1) != seq_enc.size(1):
            mask = None  # edge case: seq_len too small for full pyramid
        for layer in self.layers:
            seq_enc, _ = layer(seq_enc, slf_attn_mask=mask)

        return seq_enc


class Decoder(nn.Module):
    """Pyraformer Decoder."""
    
    def __init__(self, config: PyraformerConfig, mask: torch.Tensor):
        """
        Args:
            config: PyraformerConfig instance
            mask: Causal attention mask for decoder
        """
        super().__init__()
        
        self.model_type = 'Pyraformer'
        self.mask = mask
        
        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                config.d_model, config.d_inner, config.n_head,
                config.d_k, config.d_v, dropout=config.dropout,
                normalize_before=config.norm_first
            )
            for _ in range(2)  # Typically 2 decoder layers
        ])
        
        # Decoder embedding
        if config.embed_type == 'CustomEmbedding':
            self.dec_embedding = CustomEmbedding(
                config.enc_in, config.d_model, config.covariate_size,
                config.seq_num, config.dropout
            )
        else:
            self.dec_embedding = DataEmbedding(
                config.enc_in, config.d_model, config.dropout
            )
    
    def forward(self, x_dec: torch.Tensor, x_mark_dec: torch.Tensor,
                enc_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_dec: Decoder input (batch, pred_len, enc_in) or (batch, label_len + pred_len, enc_in)
            x_mark_dec: Decoder time marks (batch, seq_len_dec, num_features)
            enc_output: Encoder output (batch, seq_len, d_model)
            
        Returns:
            Decoder output (batch, pred_len, d_model)
        """
        # Embedding
        dec_enc = self.dec_embedding(x_dec, x_mark_dec)
        
        # First decoder layer (cross-attention with encoder)
        dec_enc, _ = self.layers[0](dec_enc, enc_output, enc_output)
        
        # Concatenate for second layer
        refer_enc = torch.cat([enc_output, dec_enc], dim=1)
        
        # Second decoder layer - create causal mask dynamically
        batch_size = dec_enc.size(0)
        seq_len_q = dec_enc.size(1)  # pred_len or label_len + pred_len
        seq_len_kv = refer_enc.size(1)  # seq_len + (pred_len or label_len + pred_len)
        device = dec_enc.device
        
        # Create causal attention mask (no future information)
        # Shape: (seq_len_q, seq_len_kv), upper triangle = True (masked)
        causal_mask = torch.triu(
            torch.ones(seq_len_q, seq_len_kv, dtype=torch.bool, device=device),
            diagonal=1
        )
        
        # Add batch and head dimensions for broadcasting
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len_q, seq_len_kv)
        
        dec_enc, _ = self.layers[1](dec_enc, refer_enc, refer_enc, slf_attn_mask=causal_mask)
        
        return dec_enc


class Predictor(nn.Module):
    """Output prediction head."""
    
    def __init__(self, d_in: int, n_out: int):
        """
        Args:
            d_in: Input dimension
            n_out: Output dimension
        """
        super().__init__()
        self.linear = nn.Linear(d_in, n_out, bias=False)
        nn.init.xavier_normal_(self.linear.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x (batch, seq_len, d_in); Returns: output (batch, seq_len, n_out)"""
        return self.linear(x)


class Pyraformer(BaseTransformerModel):
    """
    Pyraformer: Pyramidal Attention based Transformer for time series.
    
    Implements low-complexity multi-scale attention for efficient long-range forecasting.
    """
    
    def __init__(self, config: PyraformerConfig):
        """
        Args:
            config: PyraformerConfig instance
        """
        self.config = config
        self._validate_config()
        
        super().__init__(config)
        self._build_model()
        
        # Move mask to correct device during forward pass
        self.device_initialized = False
    
    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config  # PyraformerConfig object
        return [
            ('d_model',       c.d_model),
            ('n_head',        c.n_head),
            ('n_layer',       c.n_layer),
            ('d_inner',       c.d_inner),
            ('window_size',   c.window_size),
            ('inner_size',    c.inner_size),
            ('decoder_type',  c.decoder_type),
            ('dropout',       c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate configuration specific to Pyraformer."""
        if not isinstance(self.config, PyraformerConfig):
            raise TypeError(f"config must be PyraformerConfig, got {type(self.config)}")
        
        # Additional Pyraformer-specific validations
        if self.config.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.config.seq_len}")
        if self.config.pred_len <= 0:
            raise ValueError(f"pred_len must be positive, got {self.config.pred_len}")
        if len(self.config.window_size) == 0:
            raise ValueError("window_size list cannot be empty")
    
    def _build_model(self) -> None:
        """Build Pyraformer architecture."""
        config = self.config
        
        # Encoder
        self.encoder = Encoder(config)
        
        # Decoder (optional, for attention decoder type)
        if config.decoder_type == 'attention':
            # Create causal mask for decoder
            # Simple approach: allow causal attention
            dec_mask = torch.triu(
                torch.ones(config.pred_len, config.pred_len + config.seq_len),
                diagonal=1
            ).bool()
            self.register_buffer('dec_mask', dec_mask)
            self.decoder = Decoder(config, dec_mask)
            self.predictor = Predictor(config.d_model, config.c_out)
        elif config.decoder_type == 'FC':
            # Fully connected prediction head
            # For FC decoder, use last hidden state directly
            self.predictor = Predictor(config.d_model, config.pred_len * config.c_out)
        else:
            raise ValueError(f"Unknown decoder_type: {config.decoder_type}")
    
    def forward(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor,
                x_dec: Optional[torch.Tensor] = None,
                x_mark_dec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for Pyraformer.
        
        Args:
            x_enc: Encoder input (batch, seq_len, enc_in)
            x_mark_enc: Encoder temporal marks (batch, seq_len, num_features)
            x_dec: Decoder input (batch, pred_len, dec_in), optional
            x_mark_dec: Decoder temporal marks (batch, pred_len, num_features), optional
            
        Returns:
            predictions: Forecasted values (batch, pred_len, c_out)
        """
        # Encoder
        enc_output = self.encoder(x_enc, x_mark_enc)
        
        if self.config.decoder_type == 'attention':
            # Decoder with cross-attention
            dec_output = self.decoder(x_dec, x_mark_dec, enc_output)
            predictions = self.predictor(dec_output)
        else:  # FC decoder
            # Take last hidden state and predict via fully-connected
            last_output = enc_output[:, -1, :]  # (batch, d_model)
            predictions = self.predictor(last_output)
            predictions = predictions.view(
                predictions.size(0), self.config.pred_len, self.config.c_out
            )
        
        return predictions
    
    def _unpack_batch(self, batch):
        """Accept canonical dict {x, y, x_mark?} or legacy 7-tuple format.

        Returns (x_enc, x_mark_enc, x_dec, x_mark_dec, y).
        Decoder inputs are built from the encoder data when not supplied.
        """
        if isinstance(batch, dict):
            x_enc = batch["x"]
            y = batch["y"]
            x_mark_enc = batch.get("x_mark", None)
        elif isinstance(batch, (tuple, list)) and len(batch) >= 7:
            # Legacy format: (x_enc, x_mark_enc, x_dec, x_mark_dec, y, mean, std)
            x_enc, x_mark_enc, x_dec_given, x_mark_dec_given, y = (
                batch[0], batch[1], batch[2], batch[3], batch[4]
            )
            return x_enc, x_mark_enc, x_dec_given, x_mark_dec_given, y
        elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
            x_enc, y = batch[0], batch[-1]
            x_mark_enc = batch[1] if len(batch) >= 3 else None
        else:
            raise ValueError(f"Unexpected pyraformer batch format: {type(batch)}")

        # Build x_dec / x_mark_dec for attention decoder when not supplied by caller
        if self.config.decoder_type == 'attention':
            x_dec = x_enc[:, -self.config.pred_len:, :] if x_enc is not None else None
            if x_mark_enc is not None:
                x_mark_dec = x_mark_enc[:, -self.config.pred_len:, :]
            else:
                x_mark_dec = None
        else:
            x_dec = None
            x_mark_dec = None

        return x_enc, x_mark_enc, x_dec, x_mark_dec, y

    def train_step(self, batch, optimizer: torch.optim.Optimizer,
                   loss_fn: nn.Module, device: str = "cpu") -> float:
        """
        Training step for Pyraformer.

        Accepts canonical dict ``{x, y, x_mark?}`` from ``fit()`` as well as
        the legacy 7-tuple format.

        Returns:
            loss: Batch loss value
        """
        self.train()
        self.to(device)

        x_enc, x_mark_enc, x_dec, x_mark_dec, y = self._unpack_batch(batch)
        x_enc = x_enc.to(device).float()
        y = y.to(device).float()
        if x_mark_enc is not None:
            x_mark_enc = x_mark_enc.to(device).float()
        else:
            x_mark_enc = torch.zeros(
                x_enc.shape[0], x_enc.shape[1], 4, device=device, dtype=torch.float32
            )
        if x_dec is not None:
            x_dec = x_dec.to(device).float()
        if x_mark_dec is not None:
            x_mark_dec = x_mark_dec.to(device).float()

        optimizer.zero_grad()
        predictions = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = loss_fn(predictions, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()
        return loss.item()

    def eval_step(self, batch, loss_fn: nn.Module,
                  device: str = "cpu") -> Tuple[float, Dict[str, Any]]:
        """
        Evaluation step for Pyraformer.

        Accepts canonical dict ``{x, y, x_mark?}`` from ``fit()`` as well as
        the legacy 7-tuple format.

        Returns:
            Tuple of (loss_value, metrics_dict).
        """
        self.eval()
        self.to(device)

        x_enc, x_mark_enc, x_dec, x_mark_dec, y = self._unpack_batch(batch)
        x_enc = x_enc.to(device).float()
        y = y.to(device).float()
        if x_mark_enc is not None:
            x_mark_enc = x_mark_enc.to(device).float()
        else:
            x_mark_enc = torch.zeros(
                x_enc.shape[0], x_enc.shape[1], 4, device=device, dtype=torch.float32
            )
        if x_dec is not None:
            x_dec = x_dec.to(device).float()
        if x_mark_dec is not None:
            x_mark_dec = x_mark_dec.to(device).float()

        with torch.no_grad():
            predictions = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
            loss = loss_fn(predictions, y)

        mse = nn.MSELoss()(predictions, y).item()
        mae = nn.L1Loss()(predictions, y).item()
        return loss.item(), {"mse": mse, "mae": mae}
