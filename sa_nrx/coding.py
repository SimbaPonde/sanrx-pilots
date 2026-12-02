"""5G NR LDPC coding for BLER (uses Sionna's PyTorch LDPC: pip install sionna --no-deps).

One codeword per slot fills all data REs of that pilot pattern, so every pilot density
uses the same code rate and denser pilots pay in payload (k): goodput = (1 - BLER) * k.
Coded bits are spread over the grid with a fixed random interleaver."""
import torch

from .config import SysConfig


class SlotCode:
    def __init__(self, cfg: SysConfig, pilot_mask: torch.Tensor, rate=0.5, num_iter=20, device="cpu"):
        from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
        self.cfg, self.mask = cfg, ~pilot_mask                                   # data REs [T,K]
        self.n = int(self.mask.sum().item()) * cfg.bits_per_sym
        self.k = int(round(self.n * rate))
        self.enc = LDPC5GEncoder(k=self.k, n=self.n)
        self.dec = LDPC5GDecoder(self.enc, num_iter=num_iter, hard_out=True)
        g = torch.Generator().manual_seed(4321)
        self.perm = torch.randperm(self.n, generator=g).to(device)
        self.inv = torch.argsort(self.perm)
        self.device = device

    def make_bits(self, batch, gen):
        """Info bits [B,k] and the bit grid [B,T,K,4] (codeword on data REs, zeros on pilots)."""
        cfg = self.cfg
        u = torch.randint(0, 2, (batch, self.k), generator=gen, device=self.device).float()
        c = self.enc(u.cpu() if self.device == "cpu" else u).to(self.device)[:, self.perm]
        grid = torch.zeros(batch, cfg.n_sym, cfg.n_sc, cfg.bits_per_sym, device=self.device)
        grid[:, self.mask] = c.reshape(batch, -1, cfg.bits_per_sym)
        return u, grid

    def decode(self, logits):
        """logits [B,T,K,4] (log P(1)/P(0)) -> decoded info bits [B,k]."""
        llr = logits[:, self.mask].reshape(logits.shape[0], -1)[:, self.inv]
        return self.dec(llr.clamp(-20, 20))
