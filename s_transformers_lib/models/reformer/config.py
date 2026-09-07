"""Configuration for the Reformer model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ReformerConfig:
    """
    Configuration class for Reformer model.

    Paper: "Reformer: The Efficient Transformer" (ICLR 2020)
    https://arxiv.org/abs/2001.04451
    """

    # Input / Output dimensions
    seq_len: int = 96
    pred_len: int = 24
    enc_in: int = 7
    c_out: int = 7

    # Model architecture
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1

    # LSH attention parameters
    attention_type: str = 'lsh'         # 'lsh' or 'full'
    n_hashes: int = 4                   # number of hashing rounds
    n_buckets: Optional[int] = None     # auto-computed from seq_len if None
    chunk_len: int = 32                 # attention chunk length
    n_chunks_before: int = 1            # adjacent previous chunks to attend to
    n_chunks_after: int = 0             # adjacent following chunks to attend to
    attn_dropout: float = 0.0

    # Reversible layers
    use_reversible: bool = True

    # Chunked feed-forward
    ff_chunk_size: int = 0              # 0 = no chunking

    # Activation
    activation: str = 'gelu'

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def validate(self):
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.d_model > 0, "d_model must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert self.n_layers > 0, "n_layers must be positive"
        assert self.d_ff > 0, "d_ff must be positive"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        assert self.attention_type in ('lsh', 'full'), \
            "attention_type must be 'lsh' or 'full'"
        assert self.n_hashes >= 1, "n_hashes must be >= 1"
        assert self.chunk_len > 0, "chunk_len must be positive"
        assert self.n_chunks_before >= 0, "n_chunks_before must be >= 0"
        assert self.n_chunks_after >= 0, "n_chunks_after must be >= 0"
        assert self.activation in ('gelu', 'relu'), \
            "activation must be 'gelu' or 'relu'"
        if self.n_buckets is not None:
            assert self.n_buckets >= 2 and self.n_buckets % 2 == 0, \
                "n_buckets must be an even number >= 2"
        return self


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Derived from model evidence (config label_len,
# forward signature, Group-A time-mark access), NOT from the ranking project. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=True,
    supports_univariate=True,
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="encoder_only",
)
