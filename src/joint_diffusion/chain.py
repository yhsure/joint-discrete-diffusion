"""Sum-product inference in rank space. Channel zero is the constant feature."""

from importlib.util import find_spec

import torch
from torch.nn import functional as F


def _scan(matrices):
    """Normalized incoming messages and log partition, one row per chain."""
    state = torch.zeros_like(matrices[:, 0, 0])
    state[:, 0] = 1
    log_z = torch.zeros_like(state[:, 0])
    incoming = []
    for matrix in matrices.unbind(1):
        incoming.append(state)
        state = (state[:, None] @ matrix).squeeze(1)
        scale = state.sum(-1, keepdim=True)
        state = state / scale
        log_z = log_z + scale.squeeze(-1).log()
    return torch.stack(incoming, 1), log_z + state[:, 0].log()


class JointDistribution:
    """A batch of independent chains, each conditioned on its visible tokens."""

    def __init__(self, logits, fixed, a, b, gate, block_size):
        self.fixed, self.a, self.b, self.gate = fixed, a, b, gate
        self.block_size = min(block_size, fixed.size(1))
        known = fixed >= 0
        # Ignore the predictor at fixed positions, including any all-masked rows.
        self.log_p = logits.masked_fill(known[..., None], 0).log_softmax(-1)
        self.p = self.log_p.exp().masked_fill(known[..., None], 0)
        self.p = self.p.scatter_add(-1, fixed.clamp_min(0)[..., None], known.float()[..., None])

        # M_i = sum_x p_i(x) b(x) [gate_i * a(x)]^T. No vocab-by-vocab table.
        features = (b[:, :, None] * a[:, None, :]).flatten(1)
        moments = (self.p @ features).unflatten(-1, (a.size(1), a.size(1)))
        self.matrices = self._blocks(moments * gate[..., None, :])
        self.incoming, self.log_z = _scan(self.matrices)
        if not torch.isfinite(self.log_z).all():
            raise ValueError("Invalid joint distribution. Check for NaNs or fully masked logits.")

    def _blocks(self, matrices):
        batch, length, rank, _ = matrices.shape
        pad = -length % self.block_size
        if pad:
            identity = torch.eye(rank, device=matrices.device, dtype=matrices.dtype)
            matrices = torch.cat((matrices, identity.expand(batch, pad, rank, rank)), dim=1)
        return matrices.reshape(-1, self.block_size, rank, rank)

    def _unblock(self, values):
        return values.reshape(len(self.fixed), -1, *values.shape[2:])[:, : self.fixed.size(1)]

    def log_prob(self, tokens, *, observed=None):
        """Log probability per sequence. Integrate out positions outside observed."""
        if tokens.shape != self.fixed.shape:
            raise ValueError("Expected one token ID per position")
        if observed is None:
            observed = torch.ones_like(tokens, dtype=torch.bool)
        if observed.shape != tokens.shape or observed.dtype != torch.bool:
            raise ValueError("Expected a boolean observed mask matching tokens")
        conflict = observed & (self.fixed >= 0) & (tokens != self.fixed)
        score = observed & (self.fixed < 0)
        ids = tokens.masked_fill(~score, 0)
        local = self.log_p.gather(-1, ids[..., None]).squeeze(-1).masked_fill(~score, 0)
        point = self.b[ids][..., :, None] * self.a[ids][..., None, :]
        matrices = torch.where(
            score[..., None, None], point * self.gate[..., None, :], self._unblock(self.matrices)
        )
        _, log_z = _scan(self._blocks(matrices))
        correction = (log_z - self.log_z).reshape(len(tokens), -1).sum(-1)
        return (local.sum(-1) + correction).masked_fill(conflict.any(-1), -torch.inf)

    def marginals(self):
        """Return exact token probabilities [batch, length, vocabulary]."""
        backward, _ = _scan(self.matrices.flip(1).transpose(-1, -2))
        left = self._unblock(self.incoming) @ self.b.T
        right = (self._unblock(backward.flip(1)) * self.gate) @ self.a.T
        mass = self.p * left * right
        return mass / mass.sum(-1, keepdim=True)

    @torch.no_grad()
    def sample(self, *, generator=None):
        """Draw one joint sequence per example by backward sampling the edges."""
        device = self.p.device
        n, length = self.matrices.shape[:2]
        edge = torch.zeros(n, device=device, dtype=torch.long)
        edges = [edge]
        u = torch.rand(n, length, device=device, dtype=torch.float64, generator=generator)
        for i in range(length - 1, 0, -1):
            column = self.matrices[:, i].gather(
                -1, edge[:, None, None].expand(-1, self.a.size(1), 1)
            )
            mass = self.incoming[:, i] * column.squeeze(-1)
            cdf = mass.double().cumsum(-1)
            # Skip zero-width intervals, including leading zeros when u = 0.
            edge = (cdf / cdf[:, -1:] <= u[:, i, None]).sum(-1)
            edges.append(edge)
        outgoing = torch.stack(edges[::-1], 1)
        incoming = F.pad(outgoing[:, :-1], (1, 0))

        # Tokens are independent given both incident channels. Use FP64 races.
        incoming, outgoing = self._unblock(incoming), self._unblock(outgoing)
        if self.p.is_cuda and find_spec("triton") is not None:
            from ._triton import draw

            return draw(self.p, self.a, self.b, incoming, outgoing, generator)

        mass = self.p.double() * self.b.T[incoming]
        mass *= self.a.T[outgoing]
        uniform = torch.rand(mass.shape, device=device, dtype=torch.float64, generator=generator)
        return (mass / -uniform.clamp_min_(torch.finfo(torch.float64).tiny).log_()).argmax(-1)
