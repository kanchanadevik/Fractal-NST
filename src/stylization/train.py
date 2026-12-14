"""Train the strength-aware multi-level style transfer network.

Example:
    python -m stylization.train --style-source natural --seed 0 --out runs/natural_s0

The script trains on CIFAR-10 images resized to 64 x 64. Style images come from natural images of the
training split, from rendered fractal images, or from an equal mixture of both. The training strength is
drawn per image from [0.2, 1.5]. The exponential moving average of the weights is saved at the end.
"""
import argparse, copy, os, json, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from .models import Enc, ResHybridNet, cstats
from .fractals import fractal_fam
from .metrics import (content_loss_per, style_dist_t, gram_dist_t, edge_loss, tv_loss, content_loss_t)

W_CONTENT, W_STYLE, W_ID, W_TV, W_EDGE, W_GRAM, W_DIV = 1.0, 10.0, 30.0, 1.0, 3.0, 3.0, 0.3
ALPHA_MIN, ALPHA_MAX = 0.2, 1.5


def load_cifar(root, size, dev):
    """CIFAR-10 training images as a float tensor in [0, 1] of shape (N, 3, size, size). The last 1,000 images are held out."""
    ds = datasets.CIFAR10(root, train=True, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    x = torch.cat([F.interpolate(x[i:i + 5000].float() / 255, size=size, mode="bilinear", align_corners=False) for i in range(0, len(x), 5000)])
    return x[:-1000].to(dev)


def style_batch(source, train_images, n, dev, size):
    def natural(k): return train_images[torch.randint(len(train_images), (k,), device=dev)]
    def fractal(k): return fractal_fam(torch.rand(k, 10, device=dev), size=size)
    if source == "natural": return natural(n)
    if source == "fractal": return fractal(n)
    return torch.cat([natural(n // 2), fractal(n - n // 2)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--style-source", choices=["natural", "fractal", "mix"], default="natural")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/proposed")
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1000 * a.seed + 17); np.random.seed(1000 * a.seed + 17)
    os.makedirs(a.out, exist_ok=True)
    train_images = load_cifar(a.data, a.size, dev)
    enc = Enc(pretrained=True).to(dev).eval()
    model = ResHybridNet().to(dev).train()
    ema = copy.deepcopy(model)
    for q in ema.parameters(): q.requires_grad = False
    opt = torch.optim.Adam(model.parameters(), 2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=2e-5)
    half = a.batch_size // 2
    t0 = time.time()
    for it in range(a.iters):
        c0 = train_images[torch.randint(len(train_images), (half,), device=dev)]
        c = torch.cat([c0, c0])                                     # paired batch: the same content with two styles
        s = style_batch(a.style_source, train_images, a.batch_size, dev, a.size)
        with torch.no_grad(): fc, fs = enc(c, True), enc(s, True)
        al = ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * torch.rand(half, device=dev); al = torch.cat([al, al])
        a4 = al.view(-1, 1, 1, 1); at = a4.clamp(max=1.0)
        sw = 1 + 2 * F.relu(al - 1); cw = 1 - F.relu(al - 1)       # above strength 1: more weight on style, less on content
        out = model(fc, fs, a4); fo = enc(out, True)
        lc = (cw * content_loss_per(fo, fc)).mean(); ls = (sw * style_dist_t(fo, fc, fs, at)).mean()
        out_id = model(fc, fc); fi = enc(out_id, True)
        lid = F.l1_loss(out_id, c) + content_loss_t(fi, fc)
        lg = (sw * gram_dist_t(fo, fc, fs, at)).mean()
        m_, s_ = cstats(fs[3]); zs = torch.cat([m_.flatten(1), s_.flatten(1)], 1)
        dz = (zs[:half] - zs[half:]).abs().mean(1); dz = dz / (dz.mean().detach() + 1e-6)
        do = (out[:half] - out[half:]).abs().mean((1, 2, 3)); ratio = do / (dz + 1e-3)
        ldiv = (1.0 / (ratio / (ratio.mean().detach() + 1e-6) + 0.5)).mean()
        loss = W_CONTENT * lc + W_STYLE * ls + W_ID * lid + W_TV * tv_loss(out) + W_EDGE * edge_loss(out, c) + W_GRAM * lg + W_DIV * ldiv
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sch.step()
        decay = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        if it % 500 == 0 or it == a.iters - 1:
            print(f"iter {it:5d}  content {lc.item():.3f}  style {ls.item():.3f}  identity {lid.item():.3f}  ({time.time() - t0:.0f} s)", flush=True)
    path = os.path.join(a.out, f"proposed_{a.style_source}_s{a.seed}.pt")
    torch.save(ema.state_dict(), path)                              # the averaged weights are the ones used for generation
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
