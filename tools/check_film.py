import os, sys
sys.path.insert(0, os.getcwd())

import torch
from models.network_swinfusion1 import SwinFusion

torch.manual_seed(0)
# same settings as options/swinir/train_swinfusion_vif.json, smaller image for speed
cfg = dict(upscale=1, in_chans=1, img_size=64, window_size=8, img_range=1.0,
           embed_dim=60, mlp_ratio=2, upsampler=None, resi_connection='1conv')

net_base = SwinFusion(**cfg)                     # no text
net_text = SwinFusion(**cfg, text_dim=1024)      # with FiLM

# give both networks the SAME weights for everything except FiLM
missing, unexpected = net_text.load_state_dict(net_base.state_dict(), strict=False)
print('only in text net:', missing)              # should list only film.* keys

n_base = sum(p.numel() for p in net_base.parameters())
n_film = sum(p.numel() for p in net_text.film.parameters())
print('params: SwinFusion {:,}, FiLM {:,} (+{:.1f}%)'.format(n_base, n_film, 100 * n_film / n_base))

net_base.eval(); net_text.eval()
A = torch.rand(2, 1, 64, 64)
B = torch.rand(2, 1, 64, 64)
T = torch.randn(2, 1024)

with torch.no_grad():
    out_base = net_base(A, B)
    out_text = net_text(A, B, T)
print('output shape:', out_text.shape)
print('1) zero init: max |difference| =', (out_base - out_text).abs().max().item())   # expect 0

# 2) gradient reaches FiLM: after one backward, its last layer gets non-zero grad
net_text.train()
loss = net_text(A, B, T).mean()
loss.backward()
print('2) grad on FiLM last layer:', net_text.film.mlp[2].weight.grad.abs().sum().item())  # expect > 0