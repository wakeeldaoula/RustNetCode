#!/usr/bin/env python3
"""MACs of one 256x256 forward pass (convolution and linear layers only) and parameter counts."""
import tempfile, torch, torch.nn as nn
from run import setup, cells

ns = {"__name__": "rustnet", "display": print}
tmp = tempfile.mkdtemp()
src = setup(ns, tmp, tmp, cpu=True)
exec(src[8].split("for nm_, mc_ in")[0], ns)

for name, net in (("RustNet", ns["RustNet"](pretrained=False)), ("U-Net (paper)", ns["UNet"](32))):
    total = []
    def hook(m, i, o):
        if isinstance(m, nn.Linear):
            total.append(m.in_features * o.numel())
        else:
            k = m.kernel_size[0] * m.kernel_size[1]
            size = i[0] if isinstance(m, nn.ConvTranspose2d) else o
            ch = m.out_channels if isinstance(m, nn.ConvTranspose2d) else m.in_channels
            total.append(size.shape[-2] * size.shape[-1] * size.shape[1] * k * ch // m.groups)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            m.register_forward_hook(hook)
    net.eval()
    with torch.no_grad():
        net(torch.zeros(1, 3, 256, 256))
    print(f"{name}: {sum(total)/1e9:.2f} GMAC per window, {sum(p.numel() for p in net.parameters())/1e6:.2f} M parameters")
