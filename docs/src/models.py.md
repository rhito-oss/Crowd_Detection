# `src/combine/models.py`

Defines the VGG19-based crowd density estimation model architecture and factory function.

# Breakdown

- `import torch`  
  Imports PyTorch for tensor operations and loading pretrained checkpoints.

- `import torch.nn as nn`  
  Imports neural network layers and base `nn.Module` class.

- `from torch.nn import functional as F`  
  Imports functional operations such as bilinear interpolation.

- `__all__ = ["vgg19"]`  
  Exports `vgg19` as the public symbol when using `from combine.models import *`.

- `model_urls = {"vgg19": "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"}`  
  Maps the `"vgg19"` model name to its official PyTorch ImageNet weights URL.

- `class VGG(nn.Module):`  
  Defines the VGG-based density estimation network.

- `def __init__(self, features):`  
  Initializes the model with a convolutional `features` backbone, a regression head (`reg_layer`) reducing 512 channels to 128, and a `density_layer` outputting a single-channel non-negative density map.

- `def forward(self, x):`  
  Runs the forward pass: extracts features, upsamples 2x via bilinear interpolation, applies `reg_layer` and `density_layer` to produce density map `mu`, and computes `mu_normed` by normalizing `mu` by its per-image sum (plus `1e-6` for numerical stability). Returns `(mu, mu_normed)`.

- `def make_layers(cfg, batch_norm=False):`  
  Builds a sequential convolutional backbone from a configuration list `cfg`, inserting `MaxPool2d` for `"M"` entries and `Conv2d` + optional `BatchNorm2d` + `ReLU` for integer channel counts.

- `cfg = {"E": [...]}`  
  Defines the standard VGG-19 ("E") layer configuration with channel counts and `"M"` max-pooling markers.

- `def vgg19(pretrained_imagenet=False):`  
  Instantiates `VGG` with the `"E"` configuration. If `pretrained_imagenet=True`, downloads the ImageNet VGG-19 weights, filters for `features.` keys, and loads them strictly into `model.features` (raising `RuntimeError` if none are found). Returns the `model`.
