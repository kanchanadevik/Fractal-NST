"""Escape-time fractal renderer used for the fractal style images.

fractal_fam takes a (B, 10) tensor of parameters in [0, 1] and returns a (B, 3, size, size) image in [0, 1].
"""
import math
import torch

def _color(cnt, trap, iters, freq, phase):
    t = (0.6 * cnt / iters + 0.4 * trap / 2).unsqueeze(1)
    return 0.5 + 0.5 * torch.cos(2 * math.pi * (freq * t + phase))

MANDEL_CENTERS = torch.tensor([[-0.5, 0.0], [-0.745, 0.113], [-0.1592, 1.0317], [0.2925, 0.015], [-1.25, 0.0], [-0.7746, 0.1242]])

def fractal_fam(theta, size=64, iters=48):
    """Four families: quadratic Julia, cubic Julia, burning-ship Julia, zoomed Mandelbrot window (10 parameters in [0,1])."""
    B = theta.shape[0]; d = theta.device
    fam = (theta[:, 8] * 4).long().clamp(0, 3).view(B, 1, 1)
    r = 0.55 + 0.35 * theta[:, 0]; ph = 2 * math.pi * theta[:, 1]
    cr = (r * torch.cos(ph)).view(B, 1, 1); ci = (r * torch.sin(ph)).view(B, 1, 1)
    z1 = theta[:, 2]
    zoom = torch.where(fam.view(B) == 3, 1 + 20 * z1 ** 2, 1 + 3 * z1).view(B, 1, 1)
    rot = (2 * math.pi * theta[:, 3]).view(B, 1, 1)
    freq = (1 + 4 * theta[:, 4]).view(B, 1, 1, 1); phase = theta[:, 5:8].reshape(B, 3, 1, 1)
    cidx = (theta[:, 9] * len(MANDEL_CENTERS)).long().clamp(0, len(MANDEL_CENTERS) - 1)
    cen = MANDEL_CENTERS.to(d)[cidx]
    lin = torch.linspace(-1.6, 1.6, size, device=d)
    ys, xs = torch.meshgrid(lin, lin, indexing="ij")
    xs, ys = xs.expand(B, -1, -1) / zoom, ys.expand(B, -1, -1) / zoom
    ux = xs * torch.cos(rot) - ys * torch.sin(rot); uy = xs * torch.sin(rot) + ys * torch.cos(rot)
    mand = fam == 3
    zr = torch.where(mand, torch.zeros_like(ux), ux); zi = torch.where(mand, torch.zeros_like(uy), uy)
    cre = torch.where(mand, cen[:, 0].view(B, 1, 1) + ux, cr.expand_as(ux)); cim = torch.where(mand, cen[:, 1].view(B, 1, 1) + uy, ci.expand_as(uy))
    alive = torch.ones_like(zr); cnt = torch.zeros_like(zr); trap = torch.full_like(zr, 2.0)
    for _ in range(iters):
        qr, qi = zr * zr - zi * zi, 2 * zr * zi
        c3r, c3i = zr ** 3 - 3 * zr * zi * zi, 3 * zr * zr * zi - zi ** 3
        ar, ai = zr.abs(), zi.abs(); br, bi = ar * ar - ai * ai, 2 * ar * ai
        nr = torch.where(fam == 1, c3r, torch.where(fam == 2, br, qr)); ni = torch.where(fam == 1, c3i, torch.where(fam == 2, bi, qi))
        zr, zi = nr + cre, ni + cim
        mag = zr * zr + zi * zi
        alive = alive * (mag < 4).float(); cnt = cnt + alive
        trap = torch.minimum(trap, mag.sqrt().clamp(max=2.0))
        zr, zi = zr.clamp(-2, 2), zi.clamp(-2, 2)
    return _color(cnt, trap, iters, freq, phase)
