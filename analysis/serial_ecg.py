"""Repeated ECGs and later mortality in CODE-15 (Supplementary Fig. 13).

  CODE15_DIR=... RUN_DIR=... ECGFM_CKPT=... python analysis/serial_ecg.py --model weights/single_ecg_model.pt

The model was trained only on patients with a single ECG (training/single_ecg.py). data/serial_pairs.csv.gz lists the first and
the later ECG of each patient (the later ECG closest in age). Later ECGs are undated, so follow-up starts at a landmark:
(age difference + 1) years after the first ECG. Writes RUN_DIR/serial_ecg.json.
"""
import argparse, glob, json, os, sys
import h5py, numpy as np, pandas as pd, torch
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import rankdata, wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..'), os.path.join(HERE, '..', 'training')]
from ai_ecg.model import printout_from_10s
from single_ecg import SingleECGNet, split
C = os.environ.get('CODE15_DIR', './data') + '/'; D = os.environ.get('RUN_DIR', './runs') + '/'

ap = argparse.ArgumentParser(); ap.add_argument('--model', default='weights/single_ecg_model.pt')
ap.add_argument('--cutoff', type=float, help='optional E-score cut-off for high/low groups (none is shipped)'); a = ap.parse_args(); CUT = a.cutoff
p = pd.read_csv(os.path.join(HERE, '..', 'data', 'serial_pairs.csv.gz')); ex = pd.read_csv(C + 'exams.csv').set_index('exam_id')
f, l = ex.loc[p.first_exam_id], ex.loc[p.later_exam_id]; yes = lambda v: v.astype(str).str.lower().isin(['true', '1', '1.0']).values
T = pd.DataFrame({'age': f.age.values, 'gap': l.age.values - f.age.values, 'male': yes(f.is_male).astype(float), 'dead': yes(f.death).astype(int), 'years': f.timey.values})

# ---- scores: percentile among the validation patients of the single-ECG model ----
X = np.load(D + 'code15_f16.npy', mmap_mode='r'); row = pd.Series(np.arange(len(X)), index=np.load(D + 'targets.npz')['exam_id'])
extra = {}; need = set(p.later_exam_id) - set(row.index)      # later ECGs outside the 341,151 training exams, read from the public files
for h5 in sorted(glob.glob(C + 'exams_part*.hdf5')):
    with h5py.File(h5, 'r') as h:
        for i in np.where(np.isin(h['exam_id'][:], list(need)))[0]: extra[int(h['exam_id'][i])] = printout_from_10s(h['tracings'][i].T[None])[0]
assert len(extra) == len(need), '%d of %d extra exams found' % (len(extra), len(need))
net = SingleECGNet(); net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.model, map_location='cpu', weights_only=True).items()}); net = net.cuda().eval()


def score(ids):
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(ids), 128):
            x = np.stack([X[row[e]] if e in row.index else extra[e] for e in ids[i:i + 128]]).astype(np.float32); out.append(net(torch.from_numpy(x).cuda()).float().cpu().numpy())
    return np.concatenate(out).astype(float)


ref = np.sort(score(row.index.values[split()[1]])); pct = lambda s: 100 * np.searchsorted(ref, s) / len(ref)
T['s1'], T['s2'] = score(p.first_exam_id.values), score(p.later_exam_id.values); T['p1'], T['p2'] = pct(T.s1), pct(T.s2)

# ---- landmark analysis ----
T['t'] = T.years - T.gap - 1; T = T[T.t > 0].copy(); R = {'patients': len(T), 'deaths': int(T.dead.sum())}
d = T[((T.dead == 1) & (T.t <= 2)) | (T.t > 2)]; y = ((d.dead == 1) & (d.t <= 2)).values.astype(int); p1, p2 = d.p1.values, d.p2.values      # 2-year status known


def auc(y, x): r = rankdata(x); m = y.sum(); n = len(y) - m; return (r[y == 1].sum() - m * (m + 1) / 2) / (m * n)


B = []
for s in range(1000): i = np.random.default_rng(s).integers(0, len(y), len(y)); u, v = auc(y[i], p1[i]), auc(y[i], p2[i]); B.append((u, v, v - u))
ci = np.percentile(B, [2.5, 97.5], axis=0).round(3).T.tolist(); est = (auc(y, p1), auc(y, p2), auc(y, p2) - auc(y, p1))
R['2-year'] = {'n': len(y), 'deaths': int(y.sum()), 'auc': {k: [round(e, 3)] + c for k, e, c in zip(('first', 'later', 'difference'), est, ci)}}
for k, name in ((1, 'died'), (0, 'survived')):
    R['2-year'][name] = {'first_median': round(float(np.median(p1[y == k])), 1), 'later_median': round(float(np.median(p2[y == k])), 1), 'p': float(wilcoxon(p2[y == k], p1[y == k]).pvalue)}
for k, name in (enumerate(('low, no rise', 'low, rise', 'high, no rise', 'high, rise')) if CUT is not None else ()):
    g = T[(2 * (T.p1 >= CUT) + (T.p2 > T.p1)) == k]; R.setdefault('2-year mortality %', {})[name] = round(100 * (1 - float(KaplanMeierFitter().fit(g.t, g.dead).predict(2))), 2)
sd = T.s1.std(); c = pd.DataFrame({'t': T.t, 'dead': T.dead, 'rise': (T.s2 - T.s1) / sd, 'first': (T.s1 - T.s1.mean()) / sd, 'age': T.age + T.gap, 'male': T.male, 'gap': T.gap})
h = CoxPHFitter().fit(c, 't', 'dead').summary.loc['rise']; R['hazard ratio per SD rise'] = [round(float(h[k]), 2) for k in ('exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%')]
json.dump(R, open(D + 'serial_ecg.json', 'w'), indent=1); print(json.dumps(R, indent=1))
