"""Smoke test: builds the network with random weights and checks output shapes and one training step.

Run from the repository root with:  python tests/smoke_test.py
The encoder is built without ImageNet weights, so nothing is downloaded.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from stylization.models import Enc, ResHybridNet
from stylization.fractals import fractal_fam
from stylization.metrics import ssim, style_dist, gram_dist, content_loss_t, edge_loss, style_dist_t, gram_dist_t, content_loss_per

torch.manual_seed(0)
enc = Enc(pretrained=False).eval()
c, s = torch.rand(4, 3, 64, 64), torch.rand(4, 3, 64, 64)
fc, fs = enc(c, True), enc(s, True)
net = ResHybridNet()
out = net(fc, fs, torch.tensor([0.3, 0.7, 1.0, 1.4]).view(-1, 1, 1, 1))
assert out.shape == (4, 3, 64, 64) and float(out.min()) >= 0 and float(out.max()) <= 1
img = fractal_fam(torch.rand(4, 10))
assert img.shape == (4, 3, 64, 64)
fo = enc(out, True)
at = torch.rand(4, 1, 1, 1)
assert content_loss_per(fo, fc).shape == (4,) and style_dist_t(fo, fc, fs, at).shape == (4,) and gram_dist_t(fo, fc, fs, at).shape == (4,)
loss = content_loss_per(fo, fc).mean() + style_dist_t(fo, fc, fs, at).mean() + edge_loss(out, c)
loss.backward()
assert ssim(c, c).min() > 0.99
print("parameters:", sum(p.numel() for p in net.parameters()))
print("all checks passed")
