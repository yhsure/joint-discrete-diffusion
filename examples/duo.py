"""One uniform-noise reverse step for SDLLM-Duo, given backbone predictions."""

import math

import torch


@torch.no_grad()
def duo_step(head, logits, hidden, current, alpha_t, alpha_s):
    """Update the noisy suffix, with 0 < alpha_t < alpha_s <= 1.

    Supply aligned clean-likelihood logits from the publisher's model.
    Every token remains latent, even if it matches the clean prediction.
    """
    if not 0 < alpha_t < alpha_s <= 1:
        raise ValueError("Expected 0 < alpha_t < alpha_s <= 1")
    vocab = logits.size(-1)
    # Multiply by the uniform-corruption likelihood, dropping a common factor.
    evidence = math.log1p(alpha_t * vocab / (1 - alpha_t))
    posterior = logits.float().clone()
    posterior.scatter_add_(-1, current[..., None], torch.full_like(posterior[..., :1], evidence))
    posterior[..., 3] = -torch.inf
    clean = head(posterior, hidden).sample()

    # The reverse channel is a mixture of current, clean and uniform tokens.
    ratio = alpha_t / alpha_s
    stay = alpha_t * vocab * (clean == current).double() + ratio - alpha_t
    copy = alpha_s - alpha_t
    random = (1 - ratio) * (1 - alpha_s)
    u = torch.rand_like(stay) * (stay + copy + random)
    noise = torch.randint_like(current, vocab)
    return torch.where(u < stay, current, torch.where(u < stay + copy, clean, noise))
