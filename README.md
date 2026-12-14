# Strength-aware multi-level neural style transfer

A style transfer network that stylizes an image with a chosen strength, using natural or rendered fractal images as style sources. One trained model produces images from weak to strong stylization.

## Method in brief

- A frozen VGG19 encoder gives features at four levels (relu1_1 to relu4_1).
- Adaptive instance normalization is applied at all four levels. A style-attention branch is added at levels 3 and 4 and averaged with the normalization output.
- The transformed features are blended with the content features by the strength `alpha`.
- A multi-level decoder with skip links and residual blocks produces the image. The network has 7.33 million parameters.
- Training draws a strength from 0.2 to 1.5 for every image and uses content, style, identity, total variation, edge, Gram, and diversity terms with weight averaging.
- Style images for training come from natural images, from rendered fractal images, or from an equal mixture of both.

## Repository layout

```
src/stylization/
    models.py     encoder and the style transfer network (ResHybridNet)
    fractals.py   escape-time renderer for fractal style images (four families, ten parameters)
    metrics.py    loss terms and image-quality measures
    train.py      training script
    stylize.py    command-line tool that stylizes one image pair
tests/smoke_test.py   builds the network with random weights and checks shapes and gradients
requirements.txt
LICENSE
```

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test downloads nothing. Training and stylization download the ImageNet weights of VGG19 through torchvision on the first run.

## Train

```
cd src
python -m stylization.train --style-source natural --seed 0 --out ../runs/natural_s0
```

Options: `--style-source` is `natural`, `fractal`, or `mix`. The defaults are 5,000 iterations, a batch of 32 images, 64 x 64 pixels, the Adam optimizer with a learning rate of 2e-4 that decays to 2e-5 with a cosine schedule, gradient clipping at norm 5, and an exponential moving average of the weights. CIFAR-10 is downloaded to `--data` (default `data`). The weights saved at the end are the averaged weights.

## Stylize an image pair

```
cd src
python -m stylization.stylize --weights ../runs/natural_s0/proposed_natural_s0.pt \
    --content content.png --style style.png --alpha 1.0 --size 64 --out stylized.png
```

The strength `--alpha` can be any value from 0 to 1.5. At 0 the output reproduces the content image, at 1 it takes the style statistics, and above 1 it extrapolates beyond them.

## Render fractal style images

```python
import torch
from stylization.fractals import fractal_fam
params = torch.rand(16, 10)        # ten parameters in [0, 1] per image
images = fractal_fam(params)       # (16, 3, 64, 64) tensor in [0, 1]
```

The ten parameters set the family (quadratic Julia, cubic Julia, burning-ship Julia, or a zoomed Mandelbrot window), the constant of the iteration, the zoom, the rotation, a cosine color palette, and the window centre.
