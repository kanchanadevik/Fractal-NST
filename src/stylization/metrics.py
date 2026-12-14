"""Loss terms and image-quality measures.

ssim uses a Gaussian window of 11 x 11 pixels with sigma 1.5.
"""
import torch
import torch.nn.functional as F
from .models import cstats, mvn


def content_loss_t(fo, fc):
    return sum(F.mse_loss(mvn(fo[l]), mvn(fc[l])) for l in (2, 3))

def style_dist(fo, fs):                           # relative mean/std error (training-loss-like)
    d = 0
    for a, b in zip(fo, fs):
        ma, sa = cstats(a); mb, sb = cstats(b)
        num = ((ma - mb) ** 2).mean((1, 2, 3)) + ((sa - sb) ** 2).mean((1, 2, 3))
        den = (mb ** 2).mean((1, 2, 3)) + (sb ** 2).mean((1, 2, 3)) + 1e-6
        d = d + num / den
    return d / len(fo)

def gram_dist(fo, fs):                            # relative Gram-matrix distance (independent style metric; also an optional training term of Ours)
    d = 0
    for a, b in zip(fo, fs):
        ga, gb = a.flatten(2).float(), b.flatten(2).float()
        Ga = ga @ ga.transpose(1, 2) / ga.shape[2]; Gb = gb @ gb.transpose(1, 2) / gb.shape[2]
        d = d + ((Ga - Gb) ** 2).sum((1, 2)).sqrt() / (Gb ** 2).sum((1, 2)).sqrt().clamp_min(1e-6)
    return d / len(fo)

tv_loss = lambda x: (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()

def content_loss_per(fo, fc):
    """Per-sample content loss on relu3_1 and relu4_1 after instance normalization, shape (B,)."""
    return sum(((mvn(fo[l]) - mvn(fc[l])) ** 2).mean((1, 2, 3)) for l in (2, 3))

def style_dist_t(fo, fc, fs, at):
    """Relative mean and standard-deviation error to a target between content (at=0) and style (at=1) statistics, shape (B,)."""
    d = 0
    for a, c_, b in zip(fo, fc, fs):
        ma, sa = cstats(a); mc, sc = cstats(c_); mb, sb = cstats(b)
        tm, ts = mc + at * (mb - mc), sc + at * (sb - sc)
        num = ((ma - tm) ** 2).mean((1, 2, 3)) + ((sa - ts) ** 2).mean((1, 2, 3))
        d = d + num / ((tm ** 2).mean((1, 2, 3)) + (ts ** 2).mean((1, 2, 3)) + 1e-6)
    return d / len(fo)

def gram_dist_t(fo, fc, fs, at):
    """Relative Gram distance to a Gram matrix interpolated between content and style, shape (B,). at has shape (B,1,1,1)."""
    d = 0
    for a, c_, b in zip(fo, fc, fs):
        ga, gc, gb = (x.flatten(2).float() for x in (a, c_, b))
        Ga, Gc, Gb = ga @ ga.transpose(1, 2) / ga.shape[2], gc @ gc.transpose(1, 2) / gc.shape[2], gb @ gb.transpose(1, 2) / gb.shape[2]
        Gt = Gc + at.view(-1, 1, 1) * (Gb - Gc)
        d = d + ((Ga - Gt) ** 2).sum((1, 2)).sqrt() / (Gt ** 2).sum((1, 2)).sqrt().clamp_min(1e-6)
    return d / len(fo)

def edge_loss(out, c):
    """One minus the correlation of gradient-magnitude maps of output and content image."""
    def mag(x):
        g = x.mean(1, keepdim=True)
        dx = (g[:, :, :, 1:] - g[:, :, :, :-1])[:, :, :-1, :]; dy = (g[:, :, 1:, :] - g[:, :, :-1, :])[:, :, :, :-1]
        return (dx * dx + dy * dy + 1e-6).sqrt()
    a, b = mag(out), mag(c)
    a = a - a.mean((1, 2, 3), keepdim=True); b = b - b.mean((1, 2, 3), keepdim=True)
    corr = (a * b).sum((1, 2, 3)) / ((a * a).sum((1, 2, 3)).sqrt() * (b * b).sum((1, 2, 3)).sqrt() + 1e-6)
    return (1 - corr).mean()


_WIN = {}


def _window(device, size=11, sigma=1.5):
    key = str(device)
    if key not in _WIN:
        g = torch.arange(size).float() - size // 2
        g = torch.exp(-g ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        _WIN[key] = (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous().to(device)
    return _WIN[key]


def ssim(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    win = _window(x.device)
    mx, my = F.conv2d(x, win, groups=3), F.conv2d(y, win, groups=3)
    sxx = F.conv2d(x * x, win, groups=3) - mx ** 2
    syy = F.conv2d(y * y, win, groups=3) - my ** 2
    sxy = F.conv2d(x * y, win, groups=3) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean((1, 2, 3))
