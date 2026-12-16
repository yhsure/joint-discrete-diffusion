"""Generate a continuation with iLLaDA and a trained joint head."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

from joint_diffusion import JointHead

MODEL = "GSAI-ML/iLLaDA-8B-Base"
REVISION = "a1b5b5f8a31a3854a46205ee584178c04b45ec9a"
MASK = 5


def load_backbone(name):
    # This pinned model uses custom code supplied by the backbone authors.
    options = {"trust_remote_code": True, "revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(name, **options)
    model = AutoModel.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="sdpa", **options
    )
    return model.eval().requires_grad_(False).cuda(), tokenizer


@torch.no_grad()
def load_head(path, model):
    with safe_open(path, framework="pt") as f:
        info = f.metadata()
    head = JointHead.from_pretrained(path, model.get_output_embeddings().weight)
    if "run" in info:
        # The shared head was fitted with two successive LoRA updates. Round
        # back to BF16 after each update, in the same order used for evaluation.
        for stage in (1, 2):
            adapter = path.with_name(f"shared-{info['run']}-stage{stage}.safetensors")
            with safe_open(adapter, framework="pt", device="cuda:0") as f:
                meta = f.metadata()
                if meta["source_sha256"] != info["source_sha256"] or int(meta["stage"]) != stage:
                    raise ValueError("The adapter and head must come from the same run")
                scale = float(meta["scale"]) * int(meta["alpha"]) / int(meta["rank"])
                keys = f.keys()
                for key in keys:
                    if key.endswith(".A"):
                        layer = key.removesuffix(".A")
                        weight = model.get_submodule(layer).weight
                        delta = f.get_tensor(layer + ".B") @ f.get_tensor(key)
                        weight.copy_(weight.float() + scale * delta)
    return head


def predict(model, prefix, current):
    tokens = torch.cat((prefix, current), dim=1)
    hidden = model.model(tokens).last_hidden_state[:, prefix.size(1) :]
    logits = model.lm_head(hidden).float()
    logits[..., MASK] = -torch.inf
    return logits, hidden


@torch.inference_mode()
def generate(model, head, prefix, length, steps, seed=0):
    """Use a fresh joint draw at each step and reveal a random subset."""
    torch.manual_seed(seed)
    reveal_rng = torch.Generator(device=prefix.device).manual_seed(seed + 10_000_000)
    current = prefix.new_full((len(prefix), length), MASK)
    for remaining in range(steps, 0, -1):
        logits, hidden = predict(model, prefix, current)
        unknown = current == MASK
        fixed = current.masked_fill(unknown, -1)
        clean = head(logits, hidden, fixed=fixed).sample()
        reveal = (
            torch.rand(
                current.shape, device=current.device, dtype=torch.float64, generator=reveal_rng
            )
            < 1 / remaining
        )
        current = torch.where(unknown & reveal, clean, current)
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--head", type=Path, default=Path("illada.safetensors"))
    parser.add_argument("--model", default=MODEL, help="Local snapshot or pinned Hub model")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.length < 1 or args.steps < 1:
        parser.error("length and steps must be positive")
    model, tokenizer = load_backbone(args.model)
    head = load_head(args.head, model)
    prefix = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    result = generate(model, head, prefix, args.length, args.steps, args.seed)
    print(args.prompt + tokenizer.decode(result[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
