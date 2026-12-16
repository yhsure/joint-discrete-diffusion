"""Fit an iLLaDA joint head to a plain text file on a single GPU."""

import argparse
from pathlib import Path

import torch
from illada import MASK, MODEL, load_backbone, predict

from joint_diffusion import JointHead


def reconstruction_loss(model, head, tokens):
    prefix, clean = tokens[:, :32], tokens[:, 32:]
    # Sample a positive mask count uniformly, then a subset of that size.
    batch, length = clean.shape
    count = torch.randint(1, length + 1, (batch,), device=clean.device)
    order = torch.rand(clean.shape, device=clean.device).argsort(dim=1)
    missing = order < count[:, None]
    with torch.no_grad():
        logits, hidden = predict(model, prefix, clean.masked_fill(missing, MASK))
    joint = head(logits, hidden, fixed=clean.masked_fill(missing, -1))
    return (-joint.log_prob(clean) / count).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("trained.safetensors"))
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Choose a positive step count and a new output file")

    model, tokenizer = load_backbone(args.model)
    ids = tokenizer.encode(args.text.read_text(encoding="utf-8"), add_special_tokens=False)
    if len(ids) < 160 or MASK in ids:
        parser.error("Provide at least 160 tokens of unmasked text")
    data = torch.tensor(ids).unfold(0, 160, 160)
    torch.manual_seed(0)
    head = JointHead(model.get_output_embeddings().weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0)
    for step in range(args.steps):
        batch = data[torch.randint(len(data), (4,))].cuda()
        optimizer.zero_grad(set_to_none=True)
        loss = reconstruction_loss(model, head, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            print(f"Step {step:4d}   {loss.item():.4f} nats per masked token")
    head.save_pretrained(args.output)


if __name__ == "__main__":
    main()
