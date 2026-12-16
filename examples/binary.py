"""The binary example from the Lean proofs. Only joint draws show the correlation."""

import math

import torch

from joint_diffusion import JointHead


@torch.no_grad()
def main():
    torch.manual_seed(0)
    delta, correlation = 0.95, 0.8
    head = JointHead(torch.tensor([[-1.0], [1.0]]), calibrate=False)
    for direction in (head.left, head.right):
        direction.copy_(torch.tensor([-1.0, 1.0] * 8))
    for scale in (head.log_scale_left, head.log_scale_right):
        scale.fill_(math.log(delta / 16))
    for bias in (head.bias_left, head.bias_right):
        bias.fill_(1 / 16)
    head.strength.fill_(math.log(correlation / (delta**2 - correlation)))

    # Both singletons are uniform. The two tokens agree with probability 0.9.
    logits = torch.zeros(4, 2, 2)
    hidden = torch.zeros(4, 2, 1)
    pairs = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    joint = head(logits, hidden)
    probabilities = joint.log_prob(pairs).exp().reshape(2, 2)
    print("Joint probabilities\n", probabilities)
    print("Token marginals\n", joint.marginals()[0])
    print("Agreement probability", probabilities.trace().item())


if __name__ == "__main__":
    main()
