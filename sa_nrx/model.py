"""Convolutional neural receivers.

  nrx : pilot-only. Received grid, LS pilot estimate, pilot mask, noise level.
  sa  : + sensing-parametric channel estimate and its LLRs, mixed by a learned trust gate.
  sac : sa + the radar's reported uncertainty as an input (also steers the gate directly),
        trained over a wider error range with random sensing dropout so it learns a clean
        pilot-only fallback. Goal: never worse than nrx, much better when sensing is good.
  nrx-da    : two-pass data-aided NRx (high-SNR floor study). Pass 1 = nrx; its LLRs give soft
              symbols, which re-estimate the channel on every RE; pass 2 refines the LLRs.
  nrx-genie : nrx fed the true channel instead of the LS estimate (diagnostic upper bound).
llr_feat: 'clip' = LLRs clipped at +-20 and scaled (original; saturates at high SNR),
          'scaled' = LLR x noise variance (an SNR-free distance feature, no saturation).
Output: bits_per_sym bit logits per RE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SysConfig
from .link import ls_interp, sensing_param_estimate, mmse_detect, _TABLES

LLR_CLIP = 20.0


def c2r(z):  # [B,R,T,K] complex -> [B,2R,T,K]
    return torch.cat([z.real, z.imag], 1)


class ResBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=(dil, 1), dilation=(dil, 1)),
            nn.GroupNorm(8, ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class NeuralReceiver(nn.Module):
    def __init__(self, cfg: SysConfig, sensing: bool, ch=64, dilations=(1, 2, 3, 2, 1, 1),
                 confidence=False, sense_dropout=0.0, genie=False, llr_feat="clip", data_aided=False):
        super().__init__()
        self.cfg, self.sensing = cfg, sensing
        self.genie, self.llr_feat, self.data_aided = genie, llr_feat, data_aided
        self.confidence = confidence and sensing
        self.sense_dropout = sense_dropout if sensing else 0.0
        n_in = 2 * cfg.n_rx * (3 if sensing else 2) + 2 + cfg.bits_per_sym * (2 if sensing else 1)
        n_in += 1 if self.confidence else 0
        self.inp = nn.Conv2d(n_in, ch, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(ch, d) for d in dilations])
        n_out = cfg.bits_per_sym + (1 if sensing else 0)     # SA-NRx: + 1 trust gate per RE
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), nn.Conv2d(ch, n_out, 1))
        nn.init.zeros_(self.out[-1].weight)   # start exactly at the classical receiver's LLRs
        nn.init.zeros_(self.out[-1].bias)
        if sensing:
            with torch.no_grad():
                self.out[-1].bias[-1] = -2.0  # gate starts mostly on the pilot (LS) LLRs
        if self.confidence:
            # per-slot gate offset from [reported uncertainty, noise level]: makes
            # "radar says it is unreliable -> trust pilots" easy to learn
            self.gate_bias = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.gate_bias[-1].weight)
            nn.init.zeros_(self.gate_bias[-1].bias)
        if data_aided:
            # pass 2 inputs: y, h_ls, h_da (soft-symbol channel on every RE), smoothed h_da,
            # reliability, pass-1 LLRs, LLRs from the smoothed h_da, pilot mask, noise level
            n2 = 2 * cfg.n_rx * 4 + 1 + 2 * cfg.bits_per_sym + 2
            self.inp2 = nn.Conv2d(n2, ch, 3, padding=1)
            self.body2 = nn.Sequential(*[ResBlock(ch, d) for d in (1, 2, 3, 1)])
            self.out2 = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), nn.Conv2d(ch, cfg.bits_per_sym, 1))
            nn.init.zeros_(self.out2[-1].weight)
            nn.init.zeros_(self.out2[-1].bias)
            self.aux = None    # pass-1 logits of the last forward (for the training loss)

    def _llr_feat(self, l, n0):
        """[B,T,K,nb] LLRs -> [B,nb,T,K] input feature."""
        if self.llr_feat == "scaled":
            f = (l * n0[:, None, None, None]).clamp(-4.0, 4.0)
        else:
            f = l.clamp(-LLR_CLIP, LLR_CLIP) / LLR_CLIP
        return f.permute(0, 3, 1, 2)

    def _confidence(self, s):
        """Radar-reported uncertainty mapped to [0, ~1.6]; 0 = confident."""
        return torch.log1p(s["sensed"]["reported"].clamp(min=0))

    def features(self, s):
        """Returns (inputs, LS LLRs, sensing LLRs or None, per-slot confidence or None)."""
        B = s["y"].shape[0]
        n0 = s["n0"]
        scale = torch.sqrt(1 + n0)[:, None, None, None]                         # keep inputs O(1)
        h_ls = s["H"] if self.genie else ls_interp(self.cfg, s)
        self._h_ls = h_ls
        llr_raw = mmse_detect(s["y"], h_ls, n0, self.cfg.bits_per_sym)
        llr_ls = llr_raw.clamp(-LLR_CLIP, LLR_CLIP)       # [B,T,K,nb]
        feats = [c2r(s["y"]) / scale, c2r(h_ls) / scale]
        llrs = [llr_ls]
        llr_se, conf = None, None
        T, K = self.cfg.n_sym, self.cfg.n_sc
        if self.sensing:
            h_se = sensing_param_estimate(self.cfg, s)
            llr_se = mmse_detect(s["y"], h_se, n0, self.cfg.bits_per_sym).clamp(-LLR_CLIP, LLR_CLIP)
            if self.confidence:
                conf = self._confidence(s)
            # "radar unavailable" slots: no sensing estimate, LLRs = pilot LLRs, reported
            # uncertainty = very high. In training: random dropout. Always: slots where the
            # radar delivered no path at all (e.g. UE not localized in the bistatic mapping),
            # which must look exactly like the dropout slots the network was trained on.
            d = ~s["sensed"]["mask"].any(1)
            if self.training and self.sense_dropout > 0:
                d = d | (torch.rand(B, device=n0.device) < self.sense_dropout)
            if d.any():
                h_se = torch.where(d[:, None, None, None], torch.zeros_like(h_se), h_se)
                llr_se = torch.where(d[:, None, None, None], llr_ls, llr_se)
                if conf is not None:
                    conf = torch.where(d, torch.full_like(conf, 2.0), conf)
            feats.append(c2r(h_se))
            llrs.append(llr_se)
        if self.llr_feat == "scaled":
            feats.append(self._llr_feat(llr_raw, n0))
            feats += [self._llr_feat(l, n0) for l in llrs[1:]]
        else:
            feats += [l.permute(0, 3, 1, 2) / LLR_CLIP for l in llrs]
        feats.append(s["pilot_mask"].float()[None, None].expand(B, 1, T, K))
        feats.append(torch.log10(n0)[:, None, None, None].expand(B, 1, T, K))
        if conf is not None:
            feats.append(conf[:, None, None, None].expand(B, 1, T, K))
        return torch.cat(feats, 1), llr_ls, llr_se, conf

    def forward(self, s, return_gate=False):
        """NRx: LS LLRs + learned correction.
        SA-NRx: per-RE gate g in [0,1] mixes sensing and LS LLRs (g = trust in sensing),
        plus a learned correction. The gate lets the network fall back to pilots when
        sensing is poor (RQ3) and makes that trust visible."""
        x, llr_ls, llr_se, conf = self.features(s)
        z = self.out(self.body(self.inp(x))).permute(0, 2, 3, 1)                # [B,T,K,4(+1)]
        nb = self.cfg.bits_per_sym
        if not self.sensing:
            l1 = llr_ls + z
            if not self.data_aided:
                return l1
            self.aux = l1
            return self._pass2(s, x, self._h_ls, l1)
        gl = z[..., nb:nb + 1]
        if conf is not None:
            gb = self.gate_bias(torch.stack([conf, torch.log10(s["n0"])], -1))   # [B,1]
            gl = gl + gb[:, None, None, :]
        g = torch.sigmoid(gl)
        out = g * llr_se + (1 - g) * llr_ls + z[..., :nb]
        if self.data_aided:      # SA-DA-NRx: the sensing-aided LLRs seed the data-aided pass
            self.aux = out
            out = self._pass2(s, x, self._h_ls, out)
        return (out, g.squeeze(-1)) if return_gate else out


    def _pass2(self, s, x1, h_ls, l1):
        """Data-aided refinement. Soft symbols from the pass-1 LLRs (detached, as in turbo
        receivers) turn every data RE into a noisy pilot; the channel is re-estimated there,
        smoothed, and pass 2 corrects the LLRs."""
        cfg, nb = self.cfg, self.cfg.bits_per_sym
        y, n0, pm = s["y"], s["n0"], s["pilot_mask"]
        pts, bits = (v.to(y.device) for v in _TABLES[nb])                       # [M], [M,nb]
        l = l1.detach()
        logp = (bits * F.logsigmoid(l)[..., None, :] + (1 - bits) * F.logsigmoid(-l)[..., None, :]).sum(-1)
        p = logp.softmax(-1)                                                     # [B,T,K,M]
        xb = (p * pts).sum(-1)                                                   # soft symbol
        var = (p * pts.abs() ** 2).sum(-1).real - xb.abs() ** 2
        xb = torch.where(pm, s["pilot_syms"], xb)
        var = torch.where(pm, torch.zeros_like(var), var).clamp(min=0)
        e = xb.abs() ** 2
        rel = e / (e + var + n0[:, None, None])                                  # [B,T,K] in [0,1)
        h_da = y * xb.conj()[:, None] / (e + var + n0[:, None, None])[:, None]   # [B,R,T,K]
        # fixed local average (3 symbols x 5 subcarriers), weighted by reliability
        B, R, T, K = h_da.shape
        ker = torch.ones(1, 1, 3, 5, device=y.device)
        w = rel[:, None]
        num = F.conv2d(c2r(h_da * w).reshape(B * 2 * R, 1, T, K), ker, padding=(1, 2)).reshape(B, 2 * R, T, K)
        den = F.conv2d(w.reshape(B, 1, T, K), ker, padding=(1, 2)).clamp(min=1e-3)
        hs = num / den
        h_sm = torch.complex(hs[:, :R], hs[:, R:])
        llr_sm = mmse_detect(y, h_sm, n0, nb)
        scale = torch.sqrt(1 + n0)[:, None, None, None]
        f = [c2r(y) / scale, c2r(h_ls) / scale, c2r(h_da) / scale, c2r(h_sm) / scale, rel[:, None],
             self._llr_feat(l1, n0), self._llr_feat(llr_sm, n0),
             pm.float()[None, None].expand(B, 1, T, K), torch.log10(n0)[:, None, None, None].expand(B, 1, T, K)]
        z2 = self.out2(self.body2(self.inp2(torch.cat(f, 1)))).permute(0, 2, 3, 1)
        return l1 + z2


def build(cfg, kind, ch=64, sense_dropout=0.0, llr_feat="clip"):
    """kind: 'nrx' | 'sa' | 'sac' | 'nrx-da' | 'sac-da' | 'nrx-genie'."""
    return NeuralReceiver(cfg, sensing=kind in ("sa", "sac", "sac-da"), ch=ch,
                          confidence=kind in ("sac", "sac-da"), sense_dropout=sense_dropout,
                          genie=(kind == "nrx-genie"), llr_feat=llr_feat, data_aided=kind.endswith("-da"))


LABEL = {"nrx": "NRx", "sa": "SA-NRx", "sac": "SA-NRx+conf", "nrx-da": "NRx-DA", "sac-da": "SA-DA-NRx",
         "nrx-genie": "NRx-genie"}
