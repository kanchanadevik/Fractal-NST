"""Strength-aware multi-level style transfer network.

The network is called as net(content_features, style_features, alpha) and returns an image in [0, 1].
The features come from the frozen VGG19 encoder Enc as a list of four tensors (relu1_1 to relu4_1).
alpha is a float or a tensor of shape (B, 1, 1, 1) with the style strength.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class Enc(nn.Module):
    def __init__(s, pretrained=True):
        super().__init__()
        v = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None).features[:21].eval()
        for p in v.parameters(): p.requires_grad = False
        s.sl = nn.ModuleList([v[:2], v[2:7], v[7:12], v[12:21]])
        s.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x, all=False):
        x = (x - s.m) / s.s; outs = []
        for l in s.sl:
            x = l(x); outs.append(x)
        return outs if all else outs[-1]

def blk(i, o, relu=True): return [nn.ReflectionPad2d(1), nn.Conv2d(i, o, 3)] + ([nn.ReLU()] if relu else [])
UP = lambda: nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
def cstats(f, eps=1e-5): return f.mean((2, 3), keepdim=True), (f.var((2, 3), keepdim=True) + eps).sqrt()
def adain(fc, fs):
    mc, sc = cstats(fc); ms, ss = cstats(fs)
    return (fc - mc) / sc * ss + ms
mvn = lambda f: F.instance_norm(f)

class Base(nn.Module):
    def forward(s, fc, fs, a=1.0): return s.render(s.prep(fc, fs), fc, a)

class SA(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.f, s.g = nn.Conv2d(c, c // 2, 1), nn.Conv2d(c, c // 2, 1); s.h, s.o = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        s.d = (c // 2) ** 0.5
    def forward(s, fc, fs):
        B, C, H, W = fc.shape
        q, k, v = s.f(mvn(fc)).flatten(2), s.g(mvn(fs)).flatten(2), s.h(fs).flatten(2)
        a = torch.softmax(q.transpose(1, 2) @ k / s.d, dim=-1)
        return s.o((v @ a.transpose(1, 2)).view(B, C, H, W)) + fc

class MultiNet(Base):
    def __init__(s):
        super().__init__()
        s.b4 = nn.Sequential(*blk(512, 256))
        s.b3 = nn.Sequential(*blk(512, 256), *blk(256, 256))
        s.b2 = nn.Sequential(*blk(256 + 128, 128), *blk(128, 128))
        s.b1 = nn.Sequential(*blk(128 + 64, 64), *blk(64, 64), *blk(64, 3, False))
        s.up = UP()
    def prep(s, fc, fs): return [adain(fc[l], fs[l]) for l in range(4)]
    def render(s, T, fc, a):
        f = [a * T[l] + (1 - a) * fc[l] for l in range(4)]
        x = s.up(s.b4(f[3]))
        x = s.up(s.b3(torch.cat([x, f[2]], 1)))
        x = s.up(s.b2(torch.cat([x, f[1]], 1)))
        return torch.sigmoid(s.b1(torch.cat([x, f[0]], 1)))

class HybridNet(MultiNet):
    def __init__(s): super().__init__(); s.sa4, s.sa3 = SA(512), SA(256)
    def prep(s, fc, fs):
        T = [adain(fc[l], fs[l]) for l in range(4)]
        T[3] = 0.5 * T[3] + 0.5 * s.sa4(fc[3], fs[3]); T[2] = 0.5 * T[2] + 0.5 * s.sa3(fc[2], fs[2])
        return T

class ResBlk(nn.Module):
    def __init__(s, c): super().__init__(); s.f = nn.Sequential(*blk(c, c), *blk(c, c, False))
    def forward(s, x): return x + s.f(x)

class ResHybridNet(HybridNet):
    def __init__(s): super().__init__(); s.r4, s.r3, s.r2 = ResBlk(256), ResBlk(256), ResBlk(128)
    def render(s, T, fc, a):
        f = [a * T[l] + (1 - a) * fc[l] for l in range(4)]
        x = s.up(s.r4(s.b4(f[3])))
        x = s.up(s.r3(s.b3(torch.cat([x, f[2]], 1))))
        x = s.up(s.r2(s.b2(torch.cat([x, f[1]], 1))))
        return torch.sigmoid(s.b1(torch.cat([x, f[0]], 1)))
