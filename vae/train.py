"""Step 2. Unsupervised median-beat VAE (beta-TCVAE, Chen et al. 2018), trained on the CODE-15 DISCOVERY half only.

  RUN_DIR=... python vae/train.py            -> RUN_DIR/vae/z24tc10/ (vae.pt, lead_scale.npy, selection_discovery.npz, figures)

The total-correlation weight (--tc 10) pushes the 24 factors toward statistical independence. No score or outcome enters the loss.
After training, factors are ranked on the discovery half by their weight in a linear regression of the AI score on the factors.
The confirmation half is only encoded here; it is tested by vae/test_markers.py.
"""
import argparse, json, os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--z', type=int, default=24); ap.add_argument('--epochs', type=int, default=60)
ap.add_argument('--sigma', type=float, default=0.15); ap.add_argument('--bs', type=int, default=256); ap.add_argument('--tag', default='z24tc10')
ap.add_argument('--tc', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
dev = 'cuda'; torch.manual_seed(a.seed); np.random.seed(a.seed)
E = os.environ.get('RUN_DIR', './runs') + '/vae/'; OUT = E + a.tag + '/'; os.makedirs(OUT, exist_ok=True)
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
MB = np.load(E + 'mbeats_f16.npy').astype(np.float32); m = pd.read_parquet(E + 'meta.parquet')
disc = np.where(m.half.values == 'discovery')[0]; rng = np.random.default_rng(0)
up = np.unique(m.pid.values[disc]); vp = set(rng.choice(up, len(up) // 10, replace=False))
va = np.array([i for i in disc if m.pid.values[i] in vp]); tr = np.array([i for i in disc if m.pid.values[i] not in vp])
SC = MB[tr].std(axis=(0, 2), keepdims=True)[0]; np.save(OUT + 'lead_scale.npy', SC)
X = np.pad(MB / SC, ((0, 0), (0, 0), (4, 4)))                      # 280 -> 288
print('train', len(tr), 'val', len(va), 'all', len(X), flush=True)

class VAE(nn.Module):
    def __init__(s, z):
        super().__init__()
        def dn(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, 2, 2), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv1d(o, o, 5, 1, 2), nn.GroupNorm(8, o), nn.SiLU())
        def upb(i, o): return nn.Sequential(nn.ConvTranspose1d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv1d(o, o, 5, 1, 2), nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(nn.Conv1d(12, 64, 7, 1, 3), nn.SiLU(), dn(64, 128), dn(128, 256), dn(256, 256), dn(256, 256))   # 288 -> 18
        s.fe = nn.Sequential(nn.Flatten(), nn.Linear(256 * 18, 512), nn.SiLU()); s.mu = nn.Linear(512, z); s.lv = nn.Linear(512, z)
        s.fd = nn.Sequential(nn.Linear(z, 512), nn.SiLU(), nn.Linear(512, 256 * 18), nn.SiLU())
        s.dec = nn.Sequential(upb(256, 256), upb(256, 256), upb(256, 128), upb(128, 64), nn.Conv1d(64, 12, 7, 1, 3))
    def encode(s, x): h = s.fe(s.enc(x)); return s.mu(h), s.lv(h).clamp(-12, 8)
    def decode(s, z): return s.dec(s.fd(z).view(-1, 256, 18))
    def forward(s, x):
        mu, lv = s.encode(x); z = mu + torch.randn_like(mu) * (0.5 * lv).exp(); return s.decode(z), mu, lv
net = VAE(a.z).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
steps = a.epochs * (len(tr) // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
Xt = torch.tensor(X); best = 1e18; log = []; NTR = len(tr); LOG2PI = float(np.log(2 * np.pi))
def total_corr(z, mu, lv):
    # log q(z_i|x_j) per dim, (B,B,D); minibatch-weighted sampling estimate of TC = E[log q(z) - sum_d log q(z_d)]
    lq = -0.5 * (LOG2PI + lv[None] + (z[:, None] - mu[None]) ** 2 / lv[None].exp()); lnb = float(np.log(z.shape[0] * NTR))
    return ((lq.sum(2).logsumexp(1) - lnb) - (lq.logsumexp(1) - lnb).sum(1)).mean()
def evaluate(idx):
    net.eval(); se = 0; kl = 0; tot = 0
    with torch.no_grad():
        for c in range(0, len(idx), 2048):
            x = Xt[idx[c:c + 2048]].to(dev); mu, lv = net.encode(x); xh = net.decode(mu)
            se += ((xh - x) ** 2)[..., 4:-4].sum().item(); tot += x[..., 4:-4].numel(); kl += (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum().item()
    net.train(); return se / tot, kl / len(idx)
for ep in range(a.epochs):
    perm = np.random.permutation(tr); beta = min(1.0, (ep + 1) / 15)
    for c in range(0, len(perm) - a.bs + 1, a.bs):
        x = Xt[perm[c:c + a.bs]].to(dev); mu, lv = net.encode(x); zz = mu + torch.randn_like(mu) * (0.5 * lv).exp(); xh = net.decode(zz)
        rec = 0.5 * ((xh - x) ** 2)[..., 4:-4].sum((1, 2)).mean() / a.sigma ** 2
        kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean(); loss = rec + beta * kl
        if a.tc != 1.0: loss = loss + beta * (a.tc - 1.0) * total_corr(zz, mu, lv)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    vmse, vkl = evaluate(va); log.append((ep, vmse, vkl)); print(f'ep {ep} val_mse {vmse:.4f} (R2 {1 - vmse:.3f}) kl {vkl:.1f}', flush=True)
    if ep >= 15 and vmse * 0.5 / a.sigma ** 2 * 288 * 12 + vkl < best: best = vmse * 0.5 / a.sigma ** 2 * 288 * 12 + vkl; torch.save(net.state_dict(), OUT + 'vae.pt')
net.load_state_dict(torch.load(OUT + 'vae.pt')); net.eval()
MU = []; LV = []
with torch.no_grad():
    for c in range(0, len(X), 4096):
        mu, lv = net.encode(Xt[c:c + 4096].to(dev)); MU.append(mu.cpu().numpy()); LV.append(lv.cpu().numpy())
MU = np.concatenate(MU); LV = np.concatenate(LV); np.save(OUT + 'z_mu.npy', MU)
active = (MU[disc].var(0) > 0.01); conf = np.where(m.half.values == 'confirmation')[0]
res = {'n_train': int(len(tr)), 'n_val': int(len(va)), 'z': a.z, 'active_dims': int(active.sum()),
       'val_R2': round(1 - evaluate(va)[0], 4), 'confirmation_R2': round(1 - evaluate(conf)[0], 4), 'mean_KL_per_dim_disc': np.round(np.mean(0.5 * (MU[disc] ** 2 + np.exp(LV[disc]) - LV[disc] - 1), 0), 3).tolist()}
# ---- factor selection on DISCOVERY half only ----
zm, zs = MU[disc].mean(0), MU[disc].std(0) + 1e-6; Zd = (MU[disc] - zm) / zs; s = m.score.values[disc]; ok = np.isfinite(s)
A = np.c_[np.ones(ok.sum()), Zd[ok]]; w = np.linalg.lstsq(A, s[ok], rcond=None)[0]; coef = w[1:]
Cd = np.corrcoef(MU[disc].T); off = np.abs(Cd[~np.eye(a.z, dtype=bool)])
res['independence_disc'] = {'tc_weight': a.tc, 'seed': a.seed, 'max_abs_corr': round(float(off.max()), 3), 'mean_abs_corr': round(float(off.mean()), 3),
                            'n_pairs_abs_corr_gt_0.2': int((off > 0.2).sum() // 2), 'gaussian_TC_nats': round(float(-0.5 * np.linalg.slogdet(Cd)[1]), 3)}
res['disc_score_R2_from_z'] = round(float(1 - ((s[ok] - A @ w) ** 2).sum() / ((s[ok] - s[ok].mean()) ** 2).sum()), 4)
order = np.argsort(-np.abs(coef)); res['factor_rank_by_|score_coef|'] = [[int(k), round(float(coef[k]), 3)] for k in order]
np.savez(OUT + 'selection_discovery.npz', zm=zm, zs=zs, coef=coef, intercept=w[0], order=order)
# ---- decodes (mV) ----
def dec(zstd):
    with torch.no_grad(): return net.decode(torch.tensor((zstd * zs + zm)[None].astype(np.float32), device=dev)).cpu().numpy()[0, :, 4:-4] * SC
pr = A @ w; p10, p50, p90 = np.percentile(pr, [10, 50, 90]); u = coef / (coef @ coef)
morph = {q: dec(u * (v - w[0])) for q, v in (('p10', p10), ('p50', p50), ('p90', p90))}
sweeps = {int(k): np.stack([dec(np.eye(a.z)[k] * v) for v in (-2, -1, 0, 1, 2)]) for k in order[:8]}
np.savez(OUT + 'decodes_discovery.npz', morph_p10=morph['p10'], morph_p50=morph['p50'], morph_p90=morph['p90'],
         **{f'sweep_f{k}': v for k, v in sweeps.items()})
tt = (np.arange(280) - 100) / 400 * 1000
fig, ax = plt.subplots(2, 6, figsize=(24, 8), dpi=90)
for i, L in enumerate(LEADS):
    x = ax.flat[i]; x.plot(tt, morph['p10'][i], color='#1565C0', lw=1.6, label='10th pct risk'); x.plot(tt, morph['p50'][i], color='0.6', lw=1, label='median')
    x.plot(tt, morph['p90'][i], color='#C62828', lw=1.6, label='90th pct risk'); x.set_title(L); x.axhline(0, color='0.8', lw=.5); x.axvline(0, color='0.85', lw=.5)
ax.flat[0].legend(fontsize=8); fig.suptitle('VAE risk morph (discovery half): decoded median beat at the 10th / 50th / 90th percentile of the AI score predicted from the 24 factors', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT + 'risk_morph.png'); plt.close(fig)
cols = plt.cm.coolwarm(np.linspace(0, 1, 5))
fig, ax = plt.subplots(8, 12, figsize=(36, 22), dpi=60)
for r_, k in enumerate(order[:8]):
    for i, L in enumerate(LEADS):
        x = ax[r_, i]
        for j in range(5): x.plot(tt, sweeps[int(k)][j, i], color=cols[j], lw=1.2)
        x.axhline(0, color='0.85', lw=.5); x.tick_params(labelsize=6)
        x.set_title((f'factor {k} (score coef {coef[k]:+.2f}) ' if i == 0 else '') + L, fontsize=9, loc='left')
fig.suptitle('Top-8 factors by AI-score weight (discovery). Lines: factor at -2, -1, 0, +1, +2 SD (blue -> red); others at mean', fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT + 'factor_sweeps.png'); plt.close(fig)
json.dump(res, open(OUT + 'train_summary.json', 'w'), indent=1); print(json.dumps(res, indent=1)); print('DONE')
