"""Autoformer model implementation"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import AutoformerConfig
from .embed import DataEmbedding_wo_pos
from .autocorrelation import AutoCorrelation, AutoCorrelationLayer
from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer
from .decomp import series_decomp, my_Layernorm


class Autoformer(BaseTransformerModel):
    """
    Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting
    Paper: https://arxiv.org/abs/2106.13008
    
    Autoformer is the first method to achieve series-wise connection with inherent O(LlogL) complexity.
    It uses AutoCorrelation mechanism and progressive decomposition architecture for time series forecasting.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Autoformer model.
        
        Args:
            config: Configuration dictionary or AutoformerConfig object
        """
        # Convert dict to AutoformerConfig if needed
        if isinstance(config, dict):
            config = AutoformerConfig(**config)
        
        super().__init__(config.to_dict())
        
        # Store config as AutoformerConfig
        self.config_obj = config
        
        # Model dimensions
        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        self.output_attention = config.output_attention
        
        # Decomposition
        kernel_size = config.moving_avg
        self.decomp = series_decomp(kernel_size)
        
        # Embedding
        # The series-wise connection inherently contains the sequential information.
        # Thus, we can discard the position embedding of transformers.
        self.enc_embedding = DataEmbedding_wo_pos(
            c_in=config.enc_in,
            d_model=config.d_model,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.dropout
        )
        self.dec_embedding = DataEmbedding_wo_pos(
            c_in=config.dec_in,
            d_model=config.d_model,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.dropout
        )
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(
                            mask_flag=False,
                            factor=config.factor,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads
                    ),
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    moving_avg=config.moving_avg,
                    dropout=config.dropout,
                    activation=config.activation
                ) for _ in range(config.e_layers)
            ],
            norm_layer=my_Layernorm(config.d_model)
        )
        
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(
                            mask_flag=True,
                            factor=config.factor,
                            attention_dropout=config.dropout,
                            output_attention=False
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads
                    ),
                    AutoCorrelationLayer(
                        AutoCorrelation(
                            mask_flag=False,
                            factor=config.factor,
                            attention_dropout=config.dropout,
                            output_attention=False
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads
                    ),
                    d_model=config.d_model,
                    c_out=config.c_out,
                    d_ff=config.d_ff,
                    moving_avg=config.moving_avg,
                    dropout=config.dropout,
                    activation=config.activation
                ) for _ in range(config.d_layers)
            ],
            norm_layer=my_Layernorm(config.d_model),
            projection=nn.Linear(config.d_model, config.c_out, bias=True)
        )
    
    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('d_model',     c.d_model),
            ('n_heads',     c.n_heads),
            ('e_layers',    c.e_layers),
            ('d_layers',    c.d_layers),
            ('d_ff',        c.d_ff),
            ('moving_avg',  c.moving_avg),
            ('factor',      c.factor),
            ('dropout',     c.dropout),
            ('activation',  c.activation),
        ]

    def _validate_config(self) -> None:
        """Validate configuration parameters"""
        required_params = [
            'seq_len', 'label_len', 'pred_len',
            'enc_in', 'dec_in', 'c_out',
            'd_model', 'n_heads', 'e_layers', 'd_layers',
            'moving_avg', 'factor'
        ]
        for param in required_params:
            if param not in self.config:
                raise ValueError(f"Missing required config parameter: {param}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        input_marks: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_input_marks: Optional[torch.Tensor] = None,
        enc_self_mask: Optional[torch.Tensor] = None,
        dec_self_mask: Optional[torch.Tensor] = None,
        dec_enc_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass of Autoformer model.
        
        Args:
            input_ids: Encoder input of shape (batch, seq_len, n_features)
            input_marks: Time features for encoder of shape (batch, seq_len, n_time_features)
            decoder_input_ids: Decoder input of shape (batch, label_len+pred_len, n_features)
            decoder_input_marks: Time features for decoder
            enc_self_mask: Optional encoder self-attention mask
            dec_self_mask: Optional decoder self-attention mask
            dec_enc_mask: Optional decoder-encoder cross-attention mask
            **kwargs: Additional arguments (for compatibility)
        
        Returns:
            output: Predictions of shape (batch, pred_len, c_out)
        """
        # Decomposition initialization
        mean = torch.mean(input_ids, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        if decoder_input_ids is None:
            decoder_input_ids = torch.zeros(
                input_ids.shape[0], self.label_len + self.pred_len, input_ids.shape[2],
                device=input_ids.device, dtype=input_ids.dtype,
            )
        zeros = torch.zeros([decoder_input_ids.shape[0], self.pred_len, decoder_input_ids.shape[2]], device=input_ids.device)
        
        seasonal_init, trend_init = self.decomp(input_ids)
        
        # Decoder input
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        
        # Encoder
        enc_out = self.enc_embedding(input_ids, input_marks)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)
        
        # Decoder
        dec_out = self.dec_embedding(seasonal_init, decoder_input_marks)
        seasonal_part, trend_part = self.decoder(
            dec_out, enc_out, 
            x_mask=dec_self_mask, 
            cross_mask=dec_enc_mask,
            trend=trend_init
        )
        
        # Final prediction
        dec_out = trend_part + seasonal_part
        
        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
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

        # Prepare decoder input. ``y_full`` (label_len + pred_len decoder
        # context) may be supplied by the dataloader; it must be moved to the
        # compute device just like the other batch tensors, otherwise the
        # torch.cat below mixes a CPU tensor with the CUDA ``dec_inp``.
        # Without y_full the decoder context is the end of the history, as in
        # Scaleformer and TFT. Slicing it from y would show the decoder the target.
        batch_y = batch.get("y_full")
        batch_y = (batch_y.float().to(device) if batch_y is not None
                   else torch.cat([x[:, -self.label_len:, :], y], dim=1))

        # Use zeros for decoder input (standard practice for Autoformer)
        dec_inp = torch.zeros(
            [batch_y.shape[0], self.pred_len, batch_y.shape[-1]]
        ).float().to(device)
        
        dec_inp = torch.cat(
            [batch_y[:, :self.label_len, :], dec_inp], dim=1
        ).float().to(device)
        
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

            # Prepare decoder input. ``y_full`` must be on the compute device
            # before the torch.cat below (see train_step for details).
            # Without y_full the decoder context is the end of the history, as in
            # Scaleformer and TFT. Slicing it from y would show the decoder the target.
            batch_y = batch.get("y_full")
            batch_y = (batch_y.float().to(device) if batch_y is not None
                       else torch.cat([x[:, -self.label_len:, :], y], dim=1))

            dec_inp = torch.zeros(
                [batch_y.shape[0], self.pred_len, batch_y.shape[-1]]
            ).float().to(device)
            
            dec_inp = torch.cat(
                [batch_y[:, :self.label_len, :], dec_inp], dim=1
            ).float().to(device)
            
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
