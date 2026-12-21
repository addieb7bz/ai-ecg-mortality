"""Decode one VAE factor at -2, -1, 0, +1, +2 SD (other factors at their CODE-15 discovery mean) in all 12 leads and plot it.

  python vae/factor_sweep.py --vae weights/vae --factor 9 --csv factor9.csv --png factor9.png
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('--vae'); ap.add_argument('--factor', type=int, default=9)
ap.add_argument('--csv'); ap.add_argument('--png'); ap.add_argument('--from-csv'); a = ap.parse_args()
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
if a.from_csv:
    d = pd.read_csv(a.from_csv)
else:
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import model as vm
    net = vm.load_vae(a.vae + '/vae.pt', dev='cpu'); S = np.load(a.vae + '/selection_discovery.npz'); SC = np.load(a.vae + '/lead_scale.npy'); rows = []
    for sd in (-2, -1, 0, 1, 2):
        z = (sd * np.eye(24)[a.factor] * S['zs'] + S['zm'])[None].astype(np.float32)
        with torch.no_grad(): b = net.decode(torch.tensor(z))[0, :, 4:-4].numpy() * SC
        rows += [(l, sd, (i - 100) * 2.5, round(float(b[j, i]), 4)) for j, l in enumerate(LEADS) for i in range(0, 280, 2)]
    d = pd.DataFrame(rows, columns=['lead', 'sd', 'ms', 'mV'])
if a.csv: d.to_csv(a.csv, index=False, lineterminator='\n')
if a.png:
    col = {-2: '#1c5cab', -1: '#86b6ef', 0: '#8a8984', 1: '#f0a3a3', 2: '#c23030'}
    fig, ax = plt.subplots(3, 4, figsize=(13, 8), dpi=130, sharex=True)
    for j, l in enumerate(LEADS):
        x = ax[j % 3, j // 3]
        for sd in [k for k in (-1, 0, 1, -2, 2) if (d.sd == k).any()]:
            g = d[(d.lead == l) & (d.sd == sd)]; x.plot(g.ms, g.mV, color=col[sd], lw=2 if abs(sd) == 2 else 1.2, label='%+d SD' % sd if sd else 'mean')
        x.axhline(0, color='0.85', lw=.8, zorder=0); x.set_title(l, loc='left', fontsize=11, fontweight='bold')
        x.spines[['top', 'right']].set_visible(False); x.tick_params(labelsize=8, colors='0.35')
    for x in ax[-1]: x.set_xlabel('ms from R peak', fontsize=9)
    for x in ax[:, 0]: x.set_ylabel('mV', fontsize=9)
    h, n = ax[0, 0].get_legend_handles_labels(); o = [n.index(k) for k in ('-2 SD', '-1 SD', 'mean', '+1 SD', '+2 SD') if k in n]
    fig.legend([h[i] for i in o], [n[i] for i in o], ncol=5, loc='upper right', frameon=False, fontsize=10)
    fig.suptitle('VAE factor %d: decoded median beat' % a.factor, x=0.01, ha='left', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(a.png, facecolor='white')
