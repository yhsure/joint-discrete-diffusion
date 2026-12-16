"""Compare the implementation to direct enumeration on tiny vocabularies."""

import pytest
import torch
from torch.nn import functional as F

from joint_diffusion import JointHead


def enumerate_law(head, logits, hidden, fixed):
    length, vocab = logits.shape
    paths = torch.cartesian_prod(*[torch.arange(vocab)] * length)
    paths = paths[((fixed < 0) | (paths == fixed)).all(1)]
    weights = logits.softmax(-1)[torch.arange(length), paths].prod(1)

    def features(side):
        direction = F.normalize(getattr(head, side), dim=0)
        scale = getattr(head, "log_scale_" + side).exp()
        bias = getattr(head, "bias_" + side)
        return F.relu(scale * (head.embedding @ direction) + bias)

    a, b = features("left"), features("right")
    eta = (head.strength + 2 * torch.tanh(head.gate(hidden) / 2)).exp()
    for i in range(length - 1):
        if (i + 1) % head.block_size:
            dot = (a[paths[:, i]] * b[paths[:, i + 1]]).sum(-1)
            weights = weights * (1 + head.rank * eta[i] * dot)
    return paths, weights / weights.sum()


@pytest.mark.parametrize("block", [1, 2, 3, 32])
def test_paths_marginals_and_gradients(block):
    torch.manual_seed(19)
    head = JointHead(torch.randn(3, 5), rank=2, block_size=block)
    with torch.no_grad():
        head.strength.fill_(0.4)
        head.gate.weight.normal_()
        head.bias_left.fill_(0.7)
        head.bias_right.fill_(0.5)
    logits = torch.randn(4, 3, requires_grad=True)
    hidden = torch.randn(4, 5)
    fixed = torch.tensor([-1, 1, -1, -1])
    paths, probs = enumerate_law(head, logits, hidden, fixed)
    dist = head(logits[None], hidden[None], fixed=fixed[None])
    marginals = (F.one_hot(paths, 3) * probs[:, None, None]).sum(0)
    torch.testing.assert_close(dist.marginals()[0], marginals)
    batch = head(
        logits.expand(len(paths), -1, -1),
        hidden.expand(len(paths), -1, -1),
        fixed=fixed.expand(len(paths), -1),
    )
    torch.testing.assert_close(batch.log_prob(paths).exp(), probs)
    observed = torch.tensor([[True, False, False, True]])
    subset = probs[(paths[:, [0, 3]] == paths[0, [0, 3]]).all(1)].sum()
    score = dist.log_prob(paths[:1], observed=observed)
    torch.testing.assert_close(score.exp()[0], subset)
    params = [logits, *head.parameters()]
    actual = torch.autograd.grad(score, params)
    expected = torch.autograd.grad(subset.log(), params, allow_unused=True)
    for grad, ref in zip(actual, expected):
        torch.testing.assert_close(grad, torch.zeros_like(grad) if ref is None else ref)


@torch.no_grad()
def test_joint_draws_recover_dependence():
    # Uniform singletons with a strong coupling. Independent draws fail this test.
    head = JointHead(torch.eye(2), rank=2, block_size=2, calibrate=False)
    head.left.copy_(torch.eye(2))
    head.right.copy_(torch.eye(2))
    head.strength.fill_(1)
    n = 12000
    dist = head(torch.zeros(n, 2, 2), torch.zeros(n, 2, 2))
    draws = dist.sample(generator=torch.Generator().manual_seed(7))
    counts = torch.bincount(2 * draws[:, 0] + draws[:, 1], minlength=4)
    _, probs = enumerate_law(head, torch.zeros(2, 2), torch.zeros(2, 2), torch.full((2,), -1))
    torch.testing.assert_close(counts / n, probs, atol=0.015, rtol=0)


def test_fixed_tokens_and_excluded_logits():
    head = JointHead(torch.eye(3), rank=2)
    logits = torch.full((1, 3, 3), -torch.inf)
    logits[0, 1, :2] = torch.tensor([0.0, -1000.0])
    fixed = torch.tensor([[2, -1, 0]])
    dist = head(logits, torch.randn(1, 3, 3), fixed=fixed)
    assert dist.sample().tolist() == [[2, 0, 0]]
    assert torch.isfinite(dist.log_prob(torch.tensor([[2, 1, 0]]))).all()
    assert dist.log_prob(torch.tensor([[2, 2, 0]])).item() == -torch.inf
    assert dist.log_prob(torch.tensor([[0, 0, 0]])).item() == -torch.inf


def test_checkpoint_roundtrip(tmp_path):
    embedding = torch.randn(128, 12, requires_grad=True)
    head = JointHead(embedding, rank=4, block_size=3)
    path = tmp_path / "head.safetensors"
    head.save_pretrained(path)
    restored = JointHead.from_pretrained(path, embedding)
    assert restored.block_size == 3 and restored.rank == 4
    assert not restored.embedding.requires_grad
    assert "embedding" not in restored.state_dict()
    torch.testing.assert_close(restored.state_dict(), head.state_dict())


def test_unknown_token_needs_support():
    head = JointHead(torch.eye(3))
    with pytest.raises(ValueError, match="fully masked"):
        head(torch.full((1, 1, 3), -torch.inf), torch.zeros(1, 1, 3))
