"""Stylize one image pair with a trained network.

Example:
    python -m stylization.stylize --weights runs/proposed/proposed_natural_s0.pt \\
        --content content.png --style style.png --alpha 1.0 --out out.png
"""
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from .models import Enc, ResHybridNet


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255).unsqueeze(0)


def stylize(net, enc, content, style, alpha):
    """content and style: (B, 3, H, W) tensors in [0, 1]. alpha: float or (B, 1, 1, 1) tensor."""
    with torch.no_grad():
        return net(enc(content, True), enc(style, True), alpha).clamp(0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="state dict saved by stylization.train")
    p.add_argument("--content", required=True)
    p.add_argument("--style", required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--out", default="stylized.png")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = Enc(pretrained=True).to(dev).eval()
    net = ResHybridNet().to(dev)
    net.load_state_dict(torch.load(a.weights, map_location=dev))
    net.eval()
    c, s = load_image(a.content, a.size).to(dev), load_image(a.style, a.size).to(dev)
    out = stylize(net, enc, c, s, a.alpha)
    Image.fromarray((out[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")).save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
