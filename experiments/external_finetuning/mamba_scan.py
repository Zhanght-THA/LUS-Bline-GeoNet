import torch
from torch.nn import functional as F

def stable(self, x, *args, **kwargs):
    assert x.dtype == torch.float64
    length = x.shape[1]
    xz = self.in_proj(x).transpose(1, 2)
    (u, z) = xz.chunk(2, dim=1)
    u = F.silu(F.conv1d(u, self.conv1d.weight, self.conv1d.bias, padding=self.d_conv - 1, groups=self.d_inner)[..., :length])
    v = self.x_proj(u.transpose(1, 2))
    (dt, b, c) = torch.split(v, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    delta = F.softplus(F.linear(dt, self.dt_proj.weight, self.dt_proj.bias)).transpose(1, 2)
    aa = torch.exp(delta[:, :, None, :] * (-self.A_log.exp())[None, :, :, None])
    bb = delta[:, :, None, :] * b.transpose(1, 2)[:, None, :, :] * u[:, :, None, :]
    offset = 1
    while offset < length:
        next_b = bb[..., offset:] + aa[..., offset:] * bb[..., :-offset]
        next_a = aa[..., offset:] * aa[..., :-offset]
        bb[..., offset:] = next_b
        aa[..., offset:] = next_a
        offset *= 2
    y = (bb * c.transpose(1, 2)[:, None, :, :]).sum(2) + self.D[None, :, None] * u
    y = y * F.silu(z)
    return self.out_proj(y.transpose(1, 2))
