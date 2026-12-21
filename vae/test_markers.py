"""Step 3. Test the 24 VAE factors, 4 beat/rhythm measures and 6 rhythm labels: CODE-15 confirmation half, then SaMi-Trop.

  CODE15_DIR=... RUN_DIR=... SAMI_DIR=... python vae/test_markers.py --vae weights/vae --sami-scores sami_scores.npy

SAMI_DIR: the public SaMi-Trop files (doi:10.5281/zenodo.4905618): exams.csv and exams.hdf5.
--sami-scores: 1-year student + combined score of each row of exams.csv (ensemble(...)['score'][:, 3] from ai_ecg).

Stage 1, CODE-15 confirmation half: logistic regression for 1-year death, adjusted for age + sex; selected if p < 0.05/34.
Stage 2, SaMi-Trop: a selected marker passes if its odds ratio and its correlation with the AI score, both adjusted for
age + sex, keep the CODE-15 direction with p < 0.05. Rhythm labels are not available in SaMi-Trop.
Odds ratios are per SD within each cohort (labels: yes vs no).
"""
import argparse, json, os, sys
import h5py, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as vm

ap = argparse.ArgumentParser(); ap.add_argument('--vae', required=True); ap.add_argument('--sami-scores', required=True)
ap.add_argument('--out', default='marker_tests.json'); a = ap.parse_args()
B = os.environ.get('CODE15_DIR', './data') + '/'; D = os.environ.get('RUN_DIR', './runs') + '/'; SAMI = os.environ['SAMI_DIR'] + '/'
S = np.load(a.vae + '/selection_discovery.npz'); SC = np.load(a.vae + '/lead_scale.npy'); net = vm.load_vae(a.vae + '/vae.pt', dev='cpu')
ZC = ['z%d' % k for k in range(24)]; CONT = ZC + ['HR', 'RRcv', 'QRSms', 'voltage']; LAB = ['AF', 'SB', 'ST', 'AVB1', 'RBBB', 'LBBB']; CAND = CONT + LAB
zs = lambda x: (np.asarray(x, float) - np.mean(x)) / np.std(x)


def odds(y, x, adj):
    f = sm.Logit(y, sm.add_constant(np.c_[x, adj])).fit(disp=0, cov_type='HC1'); ci = f.conf_int()
    return [float(np.exp(f.params[1])), float(np.exp(ci[1, 0])), float(np.exp(ci[1, 1])), float(f.pvalues[1])]


def partial_r(x, s, adj):
    X = np.c_[np.ones(len(x)), adj]; res = lambda u: u - X @ np.linalg.lstsq(X, u, rcond=None)[0]
    r = float(np.corrcoef(res(np.asarray(x, float)), res(np.asarray(s, float)))[0, 1]); dof = len(x) - 2 - adj.shape[1]
    return [r, float(2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r * r)), dof))]


# ---- CODE-15 confirmation half ----
c = pd.read_parquet(D + 'vae/meta.parquet'); conf = np.where(c.half.values == 'confirmation')[0]
MB = np.asarray(np.load(D + 'vae/mbeats_f16.npy', mmap_mode='r')[conf], dtype=np.float32); c = c.iloc[conf].reset_index(drop=True)
c[ZC] = (vm.encode(net, MB, SC, dev='cpu')[0] - S['zm']) / S['zs']; c['voltage'] = [vm.voltage(b) for b in MB]
ids = np.load(D + 'targets.npz')['exam_id']
ex = pd.read_csv(B + 'exams_excluded.csv', usecols=['exam_id', '1dAVb', 'SB', 'ST']).set_index('exam_id').loc[ids].iloc[c.row.values]
for n, col in (('SB', 'SB'), ('ST', 'ST'), ('AVB1', '1dAVb')): c[n] = ex[col].values.astype(float)
c = c[c[CAND + ['d1y', 'age', 'male']].notna().all(axis=1)].reset_index(drop=True); adj = np.c_[zs(c.age), c.male.astype(float)]
rows = []
for v in CAND:
    o = odds(c.d1y.values.astype(int), zs(c[v]) if v in CONT else c[v].values, adj)
    rows.append({'marker': v, 'code15_or': o, 'code15_r_ai': partial_r(c[v], c.score, adj), 'selected': bool(o[3] < 0.05 / len(CAND))})
nsel = sum(r['selected'] for r in rows)

# ---- SaMi-Trop ----
s = pd.read_csv(SAMI + 'exams.csv', encoding='ISO-8859-1'); s['ai'] = np.load(a.sami_scores)
s['y'] = ((pd.to_numeric(s.death, errors='coerce') == 1) & (s.timey <= 1)).astype(int)
with h5py.File(SAMI + 'exams.hdf5', 'r') as h: beats = [vm.mbeat_code15(x.T) for x in h['tracings']]
ok = np.array([b is not None for b in beats]); s = s[ok].reset_index(drop=True); beats = [b for b in beats if b is not None]
mb = np.stack([b[0] for b in beats]); s[ZC] = (vm.encode(net, mb, SC, dev='cpu')[0] - S['zm']) / S['zs']
s['HR'], s['RRcv'], s['QRSms'] = np.array([b[1:] for b in beats]).T; s['voltage'] = [vm.voltage(b) for b in mb]
s = s[s[CONT + ['ai', 'age']].notna().all(axis=1)].reset_index(drop=True); adj = np.c_[zs(s.age), s.is_male.astype(float)]
for r in rows:
    if not r['selected'] or r['marker'] not in CONT: continue
    x = s[r['marker']]; sg = np.sign(np.log(r['code15_or'][0])); o = odds(s.y.values, zs(x), adj); p = partial_r(x, s.ai, adj)
    r.update(sami_or=o, sami_r_ai=p, sami_pass=bool(np.sign(np.log(o[0])) == sg and o[3] < 0.05 and np.sign(p[0]) == sg and p[1] < 0.05
             and np.sign(r['code15_r_ai'][0]) == sg and r['code15_r_ai'][1] < 0.05 / nsel))
json.dump({'n_code15': len(c), 'n_sami': len(s), 'deaths_sami': int(s.y.sum()), 'rows': rows}, open(a.out, 'w'), indent=1)
print('n', len(c), len(s), 'deaths', int(s.y.sum()), 'pass:', [r['marker'] for r in rows if r.get('sami_pass')])
