"""Directional ReLU features on a frozen vocabulary projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .chain import JointDistribution


class JointHead(nn.Module):
    """Turn backbone logits and final hidden states into a joint distribution.

    Pass the output projection weight [vocabulary, hidden size]. Each consecutive
    group of block_size tokens forms an independent chain, including a short
    final group. Only the head parameters are saved in the state dictionary.
    """

    def __init__(self, embedding, rank=16, block_size=32, *, calibrate=True):
        super().__init__()
        if embedding.ndim != 2 or rank < 1 or block_size < 1:
            raise ValueError("Expected a vocabulary matrix and positive rank and block_size")
        self.rank, self.block_size = rank, block_size
        self.register_buffer("embedding", F.normalize(embedding.detach().float()), persistent=False)
        dim = embedding.size(1)
        options = {"device": embedding.device, "dtype": torch.float32}
        self.left = nn.Parameter(F.normalize(torch.randn(dim, rank, **options), dim=0))
        self.right = nn.Parameter(F.normalize(torch.randn(dim, rank, **options), dim=0))
        self.log_scale_left = nn.Parameter(torch.zeros(rank, **options))
        self.log_scale_right = nn.Parameter(torch.zeros(rank, **options))
        self.bias_left = nn.Parameter(torch.zeros(rank, **options))
        self.bias_right = nn.Parameter(torch.zeros(rank, **options))
        self.strength = nn.Parameter(torch.full((1,), -3.0, **options))
        self.gate = nn.Linear(dim, 1, **options)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        if calibrate:
            # Give each active direction mean mass 1/rank over the vocabulary.
            with torch.no_grad():
                for direction, scale in [
                    (self.left, self.log_scale_left),
                    (self.right, self.log_scale_right),
                ]:
                    mean = F.relu(self.embedding @ direction).mean(0)
                    scale.copy_(-math.log(rank) - mean.masked_fill(mean == 0, 1).log())

    def _features(self, direction, log_scale, bias):
        unit = F.normalize(direction.T.contiguous(), dim=1)
        projection = self.embedding @ unit.T
        return F.relu(projection * log_scale.exp() + bias)

    def forward(self, logits, hidden, *, fixed=None):
        """Use [batch, length, vocab] logits and aligned [batch, length, dim] states.

        Optional fixed [batch, length] holds visible token IDs and -1 for each
        unknown. A visible position contributes a point mass even if its logit
        is excluded. To forbid generating a token, set its logit to -inf.
        """
        vocab, dim = self.embedding.shape
        if logits.ndim != 3 or logits.size(-1) != vocab or not logits.numel():
            raise ValueError("Expected nonempty [batch, length, vocabulary] logits")
        if hidden.shape != (*logits.shape[:2], dim):
            raise ValueError("Hidden states must align with the logits")
        if fixed is None:
            fixed = logits.new_full(logits.shape[:2], -1, dtype=torch.long)
        if fixed.shape != logits.shape[:2] or fixed.dtype != torch.long:
            raise ValueError("Expected int64 fixed tokens of shape [batch, length]")

        left = self._features(self.left, self.log_scale_left, self.bias_left)
        right = self._features(self.right, self.log_scale_right, self.bias_right)
        eta = (self.strength + 2 * torch.tanh(self.gate(hidden.float()) / 2)).exp()
        # The constant channel makes every pair potential at least one.
        a = F.pad(self.rank * left, (1, 0), value=1)
        b = F.pad(right, (1, 0), value=1)
        gate = F.pad(eta.expand(-1, -1, self.rank), (1, 0), value=1)
        return JointDistribution(logits.float(), fixed, a, b, gate, self.block_size)

    def save_pretrained(self, path):
        """Write just the learned tensors and shape information as safetensors."""
        from safetensors.torch import save_file

        vocab, dim = self.embedding.shape
        metadata = {
            "kind": "head",
            "parameterization": "relu",
            "rank": str(self.rank),
            "block": str(self.block_size),
            "vocab_size": str(vocab),
            "hidden_size": str(dim),
        }
        save_file(self.state_dict(), path, metadata=metadata)

    @classmethod
    def from_pretrained(cls, path, embedding):
        """Load a local safetensors head against the matching output projection."""
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            config = f.metadata() or {}
            if config.get("kind") != "head" or config.get("parameterization") != "relu":
                raise ValueError("Expected a directional ReLU head checkpoint")
            if embedding.shape != (int(config["vocab_size"]), int(config["hidden_size"])):
                raise ValueError("Backbone projection does not match checkpoint dimensions")
            head = cls(embedding, int(config["rank"]), int(config["block"]), calibrate=False)
            keys = f.keys()
            head.load_state_dict({key: f.get_tensor(key) for key in keys})
        return head.eval()
