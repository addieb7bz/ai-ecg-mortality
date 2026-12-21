"""Median-beat VAE (24 latent factors) and the median-beat code it needs. Beats: 12 leads x 280 samples, -250..+450 ms around R, 400 Hz, mV."""
import numpy as np, torch, torch.nn as nn
from scipy.signal import butter, filtfilt, find_peaks
FS = 400; W0, W1 = -100, 180; R0 = -W0
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
b, a = butter(2, [5 / 200, 30 / 200], 'band')

class VAE(nn.Module):
    def __init__(s, z):
        super().__init__()
        def dn(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, 2, 2), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv1d(o, o, 5, 1, 2), nn.GroupNorm(8, o), nn.SiLU())
        def upb(i, o): return nn.Sequential(nn.ConvTranspose1d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv1d(o, o, 5, 1, 2), nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(nn.Conv1d(12, 64, 7, 1, 3), nn.SiLU(), dn(64, 128), dn(128, 256), dn(256, 256), dn(256, 256))
        s.fe = nn.Sequential(nn.Flatten(), nn.Linear(256 * 18, 512), nn.SiLU()); s.mu = nn.Linear(512, z); s.lv = nn.Linear(512, z)
        s.fd = nn.Sequential(nn.Linear(z, 512), nn.SiLU(), nn.Linear(512, 256 * 18), nn.SiLU())
        s.dec = nn.Sequential(upb(256, 256), upb(256, 256), upb(256, 128), upb(128, 64), nn.Conv1d(64, 12, 7, 1, 3))
    def encode(s, x): h = s.fe(s.enc(x)); return s.mu(h), s.lv(h).clamp(-12, 8)
    def decode(s, z): return s.dec(s.fd(z).view(-1, 256, 18))

def load_vae(path, z=24, dev='cuda'):
    net = VAE(z); net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); return net.to(dev).eval()

def encode(net, MB, SC, dev='cuda'):
    """MB (N,12,280) mV -> mu (N,z) and reconstruction R2 per beat (in scaled units)."""
    X = np.pad(MB.astype(np.float32) / SC, ((0, 0), (0, 0), (4, 4))); MU = []; R2 = []
    with torch.no_grad():
        for c in range(0, len(X), 2048):
            x = torch.tensor(X[c:c + 2048], device=dev); mu, _ = net.encode(x); xh = net.decode(mu)
            MU.append(mu.cpu().numpy()); R2.append((1 - ((xh - x)[..., 4:-4] ** 2).mean((1, 2))).cpu().numpy())
    return np.concatenate(MU), np.concatenate(R2)

def qrs_width(mb):
    sl_ = np.abs(np.diff(mb, axis=1)); sl_ = sl_ / (sl_[:, R0 - 40:R0 + 40].max(1, keepdims=True) + 1e-9)
    ee = np.convolve(sl_.sum(0), np.ones(5) / 5, 'same'); thr = 0.15 * ee[R0 - 40:R0 + 40].max(); l_ = h_ = R0
    while l_ > R0 - 60 and ee[l_] > thr: l_ -= 1
    while h_ < R0 + 80 and ee[h_] > thr: h_ += 1
    return (h_ - l_) / FS * 1000

def voltage(mb):
    seg = mb[:, R0 - 20:R0 + 30]; return float((np.maximum(seg.max(1), 0) - np.minimum(seg.min(1), 0)).sum())

def mbeat_code15(x):
    """x (12,4096) mV, 400 Hz, full 10 s ECG -> median beat (12,280), heart rate, RR CV, QRS width (ms); None if unusable."""
    x = np.nan_to_num(x.astype(np.float32))
    if (x.std(1) == 0).any(): return None
    bp = np.abs(filtfilt(b, a, x, axis=1)); e = (bp / (bp.max(1, keepdims=True) + 1e-9)).sum(0)
    pk, _ = find_peaks(e, distance=int(0.3 * FS), height=0.4 * np.percentile(e, 99.5))
    if len(pk) < 4: return None
    l2 = filtfilt(b, a, x[1]); pk = np.array([p - 12 + np.argmax(np.abs(l2[max(p - 12, 0):p + 13])) for p in pk])
    rr = np.diff(pk) / FS; q = [p for p in pk if 36 - W0 <= p <= 4096 - W1]
    if len(q) < 2: return None
    mb = np.median(np.stack([x[:, s + W0:s + W1] - x[:, s - 36:s - 16].mean(1, keepdims=True) for s in q]), 0)
    if not np.isfinite(mb).all() or np.abs(mb).max() >= 60: return None
    return mb, 60 / np.median(rr), np.std(rr) / np.mean(rr), qrs_width(mb)
