"""Informer model implementation.

Adapted from the reference implementation (https://github.com/zhouhaoyi/Informer2020,
Apache-2.0) and Time-Series-Library (https://github.com/thuml/Time-Series-Library, MIT),
and modified to the library's unified contract; see THIRD_PARTY_NOTICES.md.
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import InformerConfig
from .embed import DataEmbedding
from .attn import (
    FullAttention, ProbAttention, AttentionLayer
)
from .encoder import (
    Encoder, EncoderLayer, ConvLayer, EncoderStack
)
from .decoder import Decoder, DecoderLayer


class Informer(BaseTransformerModel):
    """
    Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting
    Paper: https://arxiv.org/abs/2012.07436
    
    Implements the Informer model with ProbSparse attention for efficient
    time-series forecasting.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Informer model.
        
        Args:
            config: Configuration dictionary or InformerConfig object
        """
        # Convert dict to InformerConfig if needed
        if isinstance(config, dict):
            config = InformerConfig(**config)
        
        super().__init__(config.to_dict())
        
        # Store config as InformerConfig
        self.config_obj = config
        
        # Model dimensions
        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        
        self.attn_type = config.attn_type
        self.output_attention = False
        
        # Embeddings
        self.enc_embedding = DataEmbedding(
            c_in=config.enc_in,
            d_model=config.hidden_size,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.hidden_dropout_prob
        )
        self.dec_embedding = DataEmbedding(
            c_in=config.dec_in,
            d_model=config.hidden_size,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.hidden_dropout_prob
        )
        
        # Attention selector
        Attn = ProbAttention if config.attn_type == 'prob' else FullAttention
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        Attn(
                            mask_flag=False,
                            factor=config.factor,
                            attention_dropout=config.attention_probs_dropout_prob,
                            output_attention=self.output_attention
                        ),
                        d_model=config.hidden_size,
                        n_heads=config.num_attention_heads,
                        mix=False
                    ),
                    d_model=config.hidden_size,
                    d_ff=config.intermediate_size,
                    dropout=config.hidden_dropout_prob,
                    activation=config.hidden_act
                ) for _ in range(config.num_hidden_layers)
            ],
            [
                ConvLayer(config.hidden_size)
                for _ in range(config.num_hidden_layers - 1)
            ] if config.distil else None,
            norm_layer=nn.LayerNorm(config.hidden_size)
        )
        
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        Attn(
                            mask_flag=True,
                            factor=config.factor,
                            attention_dropout=config.attention_probs_dropout_prob,
                            output_attention=False
                        ),
                        d_model=config.hidden_size,
                        n_heads=config.num_attention_heads,
                        mix=config.mix
                    ),
                    AttentionLayer(
                        FullAttention(
                            mask_flag=False,
                            factor=config.factor,
                            attention_dropout=config.attention_probs_dropout_prob,
                            output_attention=False
                        ),
                        d_model=config.hidden_size,
                        n_heads=config.num_attention_heads,
                        mix=False
                    ),
                    d_model=config.hidden_size,
                    d_ff=config.intermediate_size,
                    dropout=config.hidden_dropout_prob,
                    activation=config.hidden_act
                ) for _ in range(config.num_hidden_layers if hasattr(config, 'num_hidden_layers') else 2)
            ],
            norm_layer=nn.LayerNorm(config.hidden_size)
        )
        
        # Output projection
        self.projection = nn.Linear(config.hidden_size, config.c_out, bias=True)
    
    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('hidden_size',           c.hidden_size),
            ('num_attention_heads',   c.num_attention_heads),
            ('num_hidden_layers',     c.num_hidden_layers),
            ('intermediate_size',     c.intermediate_size),
            ('attn_type',             c.attn_type),
            ('factor',                c.factor),
            ('distil',                c.distil),
            ('dropout',               c.hidden_dropout_prob),
        ]

    def _validate_config(self) -> None:
        """Validate configuration parameters"""
        required_params = [
            'seq_len', 'label_len', 'pred_len',
            'enc_in', 'dec_in', 'c_out',
            'hidden_size', 'num_attention_heads', 'num_hidden_layers'
        ]
        for param in required_params:
            if param not in self.config:
                raise ValueError(f"Missing required config parameter: {param}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        input_marks: torch.Tensor = None,
        decoder_input_ids: torch.Tensor = None,
        decoder_input_marks: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass of Informer model.
        
        Args:
            input_ids: Encoder input of shape (batch, seq_len, n_features)
            input_marks: Time features for encoder of shape (batch, seq_len, n_time_features)
            decoder_input_ids: Decoder input of shape (batch, label_len+pred_len, n_features)
            decoder_input_marks: Time features for decoder
            **kwargs: Additional arguments (for compatibility)
        
        Returns:
            output: Predictions of shape (batch, pred_len, c_out)
        """
        # Embed encoder input
        enc_out = self.enc_embedding(input_ids, input_marks)
        
        # Encoder
        enc_out, attns = self.encoder(enc_out)
        
        # Embed decoder input
        dec_out = self.dec_embedding(decoder_input_ids, decoder_input_marks)
        
        # Decoder
        dec_out = self.decoder(dec_out, enc_out)
        
        # Project to output dimension
        dec_out = self.projection(dec_out)
        
        # Return only the forecast part
        return dec_out[:, -self.pred_len:, :]
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> float:
        """
        Perform a single training step.
        
        Expected batch format:
        {
            'x': (batch, seq_len, n_features),
            'x_mark': (batch, seq_len, n_time_features),
            'y': (batch, pred_len, n_features),
            'y_mark': (batch, label_len+pred_len, n_time_features)
        }
        
        Args:
            batch: Batch of data
            optimizer: Optimizer instance
            loss_fn: Loss function
            device: Device to run on
        
        Returns:
            Loss value
        """
        # Extract and move data to device
        x = batch['x'].float().to(device)
        _xm = batch.get('x_mark')
        x_mark = _xm.float().to(device) if _xm is not None else None
        y = batch['y'].float().to(device)
        _ym = batch.get('y_mark')
        y_mark = _ym.float().to(device) if _ym is not None else None
        
        # Prepare decoder input with canonical fallback when y_full is absent.
        batch_y = batch.get('y_full')
        if batch_y is not None:
            batch_y = batch_y.float().to(device)

        if batch_y is not None and batch_y.shape[1] >= self.label_len:
            dec_seed = batch_y[:, :self.label_len, :]
        else:
            dec_seed = x[:, -self.label_len:, :]

        if self.config.get('padding', 0) == 0:
            dec_tail = torch.zeros(
                [x.shape[0], self.pred_len, x.shape[-1]],
                device=device,
                dtype=x.dtype,
            )
        else:
            dec_tail = torch.ones(
                [x.shape[0], self.pred_len, x.shape[-1]],
                device=device,
                dtype=x.dtype,
            )

        dec_inp = torch.cat([dec_seed, dec_tail], dim=1)
        
        # Forward pass
        outputs = self.forward(x, x_mark, dec_inp, y_mark)
        
        # Calculate loss
        loss = loss_fn(outputs, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Perform a single evaluation step.
        
        Args:
            batch: Batch of data
            loss_fn: Loss function
            device: Device to run on
        
        Returns:
            Tuple of (loss_value, metrics_dict)
        """
        with torch.no_grad():
            # Extract and move data to device
            x = batch['x'].float().to(device)
            _xm = batch.get('x_mark')
            x_mark = _xm.float().to(device) if _xm is not None else None
            y = batch['y'].float().to(device)
            _ym = batch.get('y_mark')
            y_mark = _ym.float().to(device) if _ym is not None else None
            
            # Prepare decoder input with canonical fallback when y_full is absent.
            batch_y = batch.get('y_full')
            if batch_y is not None:
                batch_y = batch_y.float().to(device)

            if batch_y is not None and batch_y.shape[1] >= self.label_len:
                dec_seed = batch_y[:, :self.label_len, :]
            else:
                dec_seed = x[:, -self.label_len:, :]

            if self.config.get('padding', 0) == 0:
                dec_tail = torch.zeros(
                    [x.shape[0], self.pred_len, x.shape[-1]],
                    device=device,
                    dtype=x.dtype,
                )
            else:
                dec_tail = torch.ones(
                    [x.shape[0], self.pred_len, x.shape[-1]],
                    device=device,
                    dtype=x.dtype,
                )

            dec_inp = torch.cat([dec_seed, dec_tail], dim=1)
            
            # Forward pass
            outputs = self.forward(x, x_mark, dec_inp, y_mark)
            
            # Calculate loss
            loss = loss_fn(outputs, y)
            
            # Calculate additional metrics
            metrics = {
                'mse': loss.item(),
                'mae': torch.mean(torch.abs(outputs - y)).item()
            }
        
        return loss.item(), metrics
