"""AI-ECG mortality model: ECG-FM encoder fine-tuned on CODE-15 with a 7-horizon survival head
(30 d, 90 d, 6 mo, 1 y, 2 y, 3 y, 5 y) and an auxiliary age target.

Two 5-fold model sets are released and averaged ("student + combined"):
  combined - trained on the 2.5 s printout format (survival + 0.1 x age loss)
  student  - same targets, distilled from a teacher that saw the full 10 s ECG of the same exam

Weights are distributed as per-fold differences from the official ECG-FM checkpoint
(wanglab/ecg-fm, MIT licence), which you download from its official source. The rebuild is bit-exact.
"""
import copy, json, os, types
import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
HORIZONS = ['30d', '90d', '6mo', '1y', '2y', '3y', '5y']
KINDS = ('combined', 'student')
FOLDS = (1, 2, 3, 4, 5)
ECGFM_REPO, ECGFM_FILE = 'wanglab/ecg-fm', 'mimic_iv_ecg_physionet_pretrained.pt'
ECGFM_REVISION = '584219ea492cdeef2e19ffbdf9c6ecc874ba427e'
ECGFM_SHA256 = '4d0142bcb485eb9f0c7845e0c19ff3463f6ae9d0e458eab69136efe90ceb9b7e'

# 2.5 s printout layout: each short lead's 2.5 s window placed at samples 1536-2559 (zeros elsewhere),
# taken from the 10 s ECG starting at these samples; lead II is the full 10 s rhythm strip.
PRINTOUT_GROUPS = [([0, 2], 614), ([3, 4, 5], 1024), ([6, 7, 8], 2048), ([9, 10, 11], 2457)]


class SurvNet(nn.Module):
    """Parameter names match training (classifier and agehead are training-only heads)."""

    def __init__(self, encoder_ckpt):
        super().__init__()
        from fairseq_signals.models import build_model_from_checkpoint
        self.base_model = build_model_from_checkpoint(encoder_ckpt)
        _am = type(self.base_model).apply_mask
        self.base_model.apply_mask = types.MethodType(lambda s, x, *q, **k: _am(s, x.float(), *q, **k), self.base_model)
        self.classifier = nn.Linear(768, 1)
        self.surv = nn.Linear(768, 7)
        self.agehead = nn.Linear(768, 1)

    def embed(self, x):
        """768-d ECG embedding."""
        out = self.base_model(source=x, mask=False)
        v = out[next(k for k in ['features', 'encoder_out', 'x'] if k in out)]
        if isinstance(v, (list, tuple)):
            v = v[0]
        return v.mean(1).float()

    def risk(self, h):
        cum = torch.cumsum(nn.functional.softplus(self.surv(h).float()), 1)   # monotone cumulative hazard
        return torch.log((-torch.expm1(-cum)).clamp_min(1e-7)) + cum          # logit P(death by horizon)

    def forward(self, x):
        return self.risk(self.embed(x))


def ecgfm_checkpoint(path=None):
    """Local ECG-FM checkpoint (argument or ECGFM_CKPT env var), else download the pinned official revision."""
    p = path or os.environ.get('ECGFM_CKPT')
    if p and os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(ECGFM_REPO, ECGFM_FILE, revision=ECGFM_REVISION)


def fp16_add_ulps(official, delta_ulps):
    """Trained fp16 weight = official weight (as fp16) shifted by an integer number of fp16 steps (int16, wrap-around)."""
    base = official.half().view(torch.int16).int()
    s = (base + delta_ulps.int() + 32768) % 65536 - 32768
    return s.short().view(torch.float16)


def make_delta(trained_sd, official_sd):
    """Inverse of rebuild: split a trained fp16 state dict into encoder deltas and full head weights."""
    delta, full = {}, {}
    for n, t in trained_sd.items():
        if n.startswith('base_model.') and t.is_floating_point():
            d = t.half().view(torch.int16).int() - official_sd[n].half().view(torch.int16).int()
            delta[n] = ((d + 32768) % 65536 - 32768).short()
        else:
            full[n] = t
    return {'delta': delta, 'full': full}


def rebuild_state_dict(official_sd, pkg):
    sd = {}
    for n, v in official_sd.items():
        if n in pkg['delta']:
            sd[n] = fp16_add_ulps(v, pkg['delta'][n]).float()
        elif n in pkg['full']:
            sd[n] = pkg['full'][n].float()
        else:
            raise KeyError('missing weight ' + n)
    return sd


def load_models(weights_dir, kinds=KINDS, folds=FOLDS, ecgfm=None, device='cpu'):
    """Returns {kind: [net_fold1, ...]}. weights_dir holds <kind>_fold<k>_delta.pt from the GitHub release."""
    template = SurvNet(ecgfm_checkpoint(ecgfm)).eval()
    official = {n: v.float() for n, v in template.state_dict().items()}
    nets = {}
    for kind in kinds:
        nets[kind] = []
        for k in folds:
            pkg = torch.load(os.path.join(weights_dir, '%s_fold%d_delta.pt' % (kind, k)), map_location='cpu', weights_only=True)
            net = copy.deepcopy(template)
            net.load_state_dict(rebuild_state_dict(official, pkg))
            nets[kind].append(net.to(device).eval())
    return nets


@torch.no_grad()
def logits(nets, x, batch=32):
    """x: (N, 12, 4096) float in mV, 400 Hz, 2.5 s printout format. Returns (n_models, N, 7) logits (fp32)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = []
    for net in nets:
        dev = next(net.parameters()).device
        out.append(np.concatenate([net(torch.from_numpy(x[i:i + batch]).to(dev)).float().cpu().numpy()
                                   for i in range(0, len(x), batch)]))
    return np.stack(out)


def load_stats(path=None):
    return json.load(open(path or os.path.join(HERE, 'code15_oof_stats.json')))


def escore(score_1y):
    """1-year ensemble score (CODE-15 SD units) -> E-score (0-100), from the out-of-fold CODE-15 distribution."""
    value, pct = np.loadtxt(os.path.join(HERE, 'escore_reference.csv'), delimiter=',', skiprows=1, unpack=True)
    return np.interp(score_1y, value, pct)


def ensemble(nets, x, stats=None, batch=32):
    """Student + combined score.

    Each fold model's logits are standardised with that model's mean/SD on its own CODE-15 validation fold
    (out-of-fold, stored in code15_oof_stats.json) and averaged over all models (equal weight per model set).
    Returns dict:
      score (N, 7)  ensemble score in CODE-15 SD units (higher = higher risk); column 3 = 1 y (pre-specified), column 0 = 30 d
      escore (N,)   E-score: percentile (0-100) of the 1-year score among the 341,151 CODE-15 ECGs
      prob  (N, 7)  mean predicted probability of death by each horizon (CODE-15 calibration; recalibrate locally)
    """
    stats = stats or load_stats()
    z_by_kind, p = [], []
    for kind, ns in nets.items():
        L = logits(ns, x, batch)
        zs = []
        for k, l in enumerate(L):
            s = stats[kind][str(k + 1)]
            zs.append((l - np.array(s['mean'])) / np.array(s['sd']))
        z_by_kind.append(np.mean(zs, 0))
        p.append(1 / (1 + np.exp(-L)))
    score = np.mean(z_by_kind, 0)
    return {'score': score, 'escore': escore(score[:, 3]), 'prob': np.concatenate(p).mean(0)}


def printout_from_10s(x10):
    """Convert full 10 s 12-lead ECGs (N, 12, 4096) to the 2.5 s printout format used by the model."""
    x10 = np.asarray(x10, dtype=np.float32)
    out = np.zeros_like(x10)
    out[:, 1] = x10[:, 1]
    for leads, s in PRINTOUT_GROUPS:
        out[:, leads, 1536:2560] = x10[:, leads, s:s + 1024]
    return out
