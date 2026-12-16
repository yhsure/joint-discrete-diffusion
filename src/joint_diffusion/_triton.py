"""Fused token sampling on GPUs. Avoids materializing FP64 vocabulary tensors."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _race(
    P,
    A,
    B,
    IN,
    OUT,
    SEED,
    SCORES,
    IDS,
    V: tl.constexpr,
    R: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    v = part * BLOCK + tl.arange(0, BLOCK)
    valid = v < V
    mass = tl.load(P + row * V + v, valid, other=0.0).to(tl.float64)
    mass *= tl.load(B + v * R + tl.load(IN + row), valid, other=0.0).to(tl.float64)
    mass *= tl.load(A + v * R + tl.load(OUT + row), valid, other=0.0).to(tl.float64)

    # A midpoint on a 52-bit grid is strictly between zero and one.
    high, low, _, _ = tl.randint4x(tl.load(SEED), row * V + v)
    bits = (high.to(tl.uint64) << 32) | low.to(tl.uint64)
    uniform = ((bits >> 12).to(tl.float64) + 0.5) * 2.220446049250313e-16
    race = tl.where(valid, mass / -libdevice.log(uniform), -1.0)
    best = tl.max(race, 0)
    index = tl.min(tl.where(race == best, v, 2147483647), 0)
    tl.store(SCORES + row * PARTS + part, best)
    tl.store(IDS + row * PARTS + part, index)


def draw(p, a, b, incoming, outgoing, generator):
    vocab = p.size(-1)
    rows, parts = p.numel() // vocab, triton.cdiv(vocab, 1024)
    scores = torch.empty((rows, parts), device=p.device, dtype=torch.float64)
    ids = torch.empty((rows, parts), device=p.device, dtype=torch.int32)
    seed = torch.randint(1, 2**63 - 1, (1,), device=p.device, generator=generator)
    with torch.cuda.device(p.device):
        _race[(rows, parts)](
            p.contiguous(),
            a.contiguous(),
            b.contiguous(),
            incoming.contiguous(),
            outgoing.contiguous(),
            seed,
            scores,
            ids,
            vocab,
            a.size(1),
            parts,
            1024,
            num_warps=4,
        )
    return ids.gather(1, scores.argmax(1, keepdim=True)).reshape(p.shape[:-1]).long()
