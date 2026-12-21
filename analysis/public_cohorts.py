"""E-score, latent-space and age/sex results in CODE-15 and SaMi-Trop (Table 3; Supplementary Figs. 7, 8, 10 and 14).

  CODE15_DIR=... RUN_DIR=... SAMI_DIR=... python analysis/public_cohorts.py --weights weights

Needs training/prepare_data.py outputs in RUN_DIR and the SaMi-Trop files exams.csv and exams.hdf5 in SAMI_DIR.
Every ECG is scored in the 2.5 s report format. In CODE-15, each ECG is scored by the two models of the fold that
did not train on it. Writes RUN_DIR/public_cohorts.json. Model outputs are cached in RUN_DIR.
"""
import argparse, json, multiprocessing as mp, os, sys
import h5py, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ai_ecg.model import escore, load_models, load_stats, printout_from_10s

C = os.environ.get('CODE15_DIR', './data') + '/'; D = os.environ.get('RUN_DIR', './runs') + '/'; SAMI = os.environ['SAMI_DIR'] + '/'
HORIZON_DAYS = {'30 d': 30, '90 d': 90, '6 mo': 182.6, '1 y': 365.25, '2 y': 730.5, '3 y': 1095.75, '5 y': 1826.25}
yes = lambda v: v.astype(str).str.lower().isin(['true', '1', '1.0']).values


def run_models(name, x, weights, batch=64):
    """Logits (10 models, N, 7) and the 768-d embedding averaged over the 10 models."""
    f = D + name + '_outputs.npz'
    if not os.path.exists(f):
        nets = load_models(weights, device='cuda'); nets = nets['combined'] + nets['student']
        L = np.zeros((10, len(x), 7), np.float32); E = np.zeros((len(x), 768), np.float32)
        with torch.no_grad():
            for a in range(0, len(x), batch):
                xb = torch.from_numpy(np.ascontiguousarray(x[a:a + batch], dtype=np.float32)).cuda()
                for j, net in enumerate(nets):
                    h = net.embed(xb); L[j, a:a + batch] = net.risk(h).cpu().numpy(); E[a:a + batch] += h.cpu().numpy() / 10
        np.savez(f, logits=L, embeddings=E)
    o = np.load(f); return o['logits'], o['embeddings']


def standardize(L):
    st = load_stats(); g = lambda q: np.array([st[k][str(i)][q][3] for k in ('combined', 'student') for i in range(1, 6)])[:, None]
    return (L[:, :, 3] - g('mean')) / g('sd')          # 1-year output


# ---- E-score vs age: time-dependent AUC (cases: death by t; controls: alive beyond t), patient bootstrap ----
G = {}


def weighted_auc(x, w, case, ctrl):
    a = np.bincount(x, w * case); b = np.bincount(x, w * ctrl); return (a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum())


def one_boot(seed):
    w = np.ones(G['n']) if seed < 0 else np.bincount(np.random.default_rng(seed).integers(0, G['n'], G['n']), minlength=G['n']).astype(float)
    return [[weighted_auc(G[k], w, *m) for k in ('score', 'age')] for m in G['masks']]


def auc_table(score, age, days, dead, n_boot):
    rows, masks = [], []
    for h, t in HORIZON_DAYS.items():
        case = dead & (days <= t); ctrl = days > t
        if case.sum() >= 10 and ctrl.sum() >= 100: rows.append({'horizon': h, 'n': int((case | ctrl).sum()), 'deaths': int(case.sum())}); masks.append((case, ctrl))
    G.update(n=len(score), masks=masks, score=np.unique(score, return_inverse=True)[1], age=np.unique(age, return_inverse=True)[1])
    est = np.array(one_boot(-1))
    with mp.get_context('fork').Pool(min(14, os.cpu_count())) as p: b = np.array(p.map(one_boot, range(n_boot), chunksize=10))
    ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist()
    for i, r in enumerate(rows):
        d = b[:, i, 0] - b[:, i, 1]
        r.update(escore_auc=round(est[i, 0], 3), escore_ci=ci(b[:, i, 0]), age_auc=round(est[i, 1], 3), age_ci=ci(b[:, i, 1]),
                 p=float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (n_boot + 1))))
    return rows


# ---- latent space ----
def residualize(z, age):
    a = (age - age.mean()) / age.std(); X = np.column_stack([np.ones_like(a), a, a * a])
    return z - X.astype(np.float32) @ np.linalg.solve(X.T @ X, (X.T.astype(np.float32) @ z).astype(float)).astype(np.float32)


def mortality_direction(z, y, w=1.0):
    a, b = (w * y).astype(np.float32), (w * (1 - y)).astype(np.float32)
    v = (a @ z).astype(float) / a.sum() - (b @ z).astype(float) / b.sum(); return v / np.linalg.norm(v)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--weights', default='weights'); ap.add_argument('--boot', type=int, default=2000); a = ap.parse_args(); R = {}
    t = np.load(D + 'targets.npz'); y0 = t['yu'].astype(float)
    ex = pd.read_csv(C + 'exams_excluded.csv').set_index('exam_id').loc[t['exam_id']]; age0 = ex.age.values.astype(float)
    fold = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'code15_split_labels.csv.gz')).fold.values
    L0, E0 = run_models('code15', np.load(D + 'code15_f16.npy', mmap_mode='r'), a.weights)
    for j, name in enumerate(['diag_survage'] * 5 + ['distill_student'] * 5):       # out-of-fold outputs, also read by vae/extract_beats.py
        f = D + '%s_f%d/val_surv7_mask0.npy' % (name, j % 5 + 1)
        if not os.path.exists(f): os.makedirs(os.path.dirname(f), exist_ok=True); np.save(f, L0[j][fold == j % 5 + 1])
    Z = standardize(L0); i = np.arange(len(fold)); s0 = (Z[fold - 1, i] + Z[fold + 4, i]) / 2

    sm = pd.read_csv(SAMI + 'exams.csv', encoding='ISO-8859-1'); dead1 = yes(sm.death); days1 = sm.timey.values * 365.25; age1 = sm.age.values.astype(float)
    with h5py.File(SAMI + 'exams.hdf5', 'r') as h: x1 = printout_from_10s(np.transpose(h['tracings'][:], (0, 2, 1)))
    L1, E1 = run_models('sami', x1, a.weights); s1 = standardize(L1).mean(0); np.save(D + 'sami_score_1y.npy', s1); y1 = (dead1 & (sm.timey.values <= 1)).astype(float)

    for name, s in (('CODE-15', s0), ('SaMi-Trop', s1)): q = escore(s); R[name] = {'n': len(s), 'escore_median_iqr': np.percentile(q, [50, 25, 75]).round(1).tolist()}
    k = t['isfirst'] & ex.timey.notna().values
    R['CODE-15']['auc'] = auc_table(s0[k], age0[k], ex.timey.values[k] * 365.25, yes(ex.death)[k], a.boot)
    R['SaMi-Trop']['auc'] = auc_table(s1, age1, days1, dead1, a.boot)

    m, sd = E0.mean(0, dtype=np.float64), E0.std(0, dtype=np.float64); z0 = ((E0 - m) / sd).astype(np.float32); z1 = ((E1 - m) / sd).astype(np.float32); del E0
    v = mortality_direction(z0, y0)
    for name, z, age, male in (('CODE-15', z0, age0, yes(ex.is_male)), ('SaMi-Trop', z1, age1, yes(sm.is_male))):
        p = z @ v; g = lambda b: round(float((p[b].mean() - p[~b].mean()) / p.std()), 2); R[name]['displacement'] = {'age>=65': g(age >= 65), 'male': g(male)}
    r0, r1 = residualize(z0, age0), residualize(z1, age1); del z0
    v0, v1 = mortality_direction(r0, y0), mortality_direction(r1, y1); cos = float(v0 @ v1); rng = np.random.default_rng(42)
    pid = pd.factorize(ex.patient_id.astype(str))[0]; npat = pid.max() + 1; B = []
    for _ in range(1000):      # patients resampled in CODE-15, records in SaMi-Trop
        w0 = np.bincount(rng.integers(0, npat, npat), minlength=npat)[pid].astype(float); w1 = np.bincount(rng.integers(0, len(y1), len(y1)), minlength=len(y1)).astype(float)
        B.append(mortality_direction(r0, y0, w0) @ mortality_direction(r1, y1, w1))
    null = [mortality_direction(r0, np.roll(y0, int(rng.integers(1, len(y0))))) @ v1 for _ in range(1999)]      # circular label shift
    R['alignment'] = {'cosine_age_adjusted': round(cos, 3), 'ci': np.percentile(B, [2.5, 97.5]).round(3).tolist(), 'angle_deg': round(float(np.degrees(np.arccos(cos))), 1),
                      'p': (1 + sum(n >= cos for n in null)) / 2000}
    json.dump(R, open(D + 'public_cohorts.json', 'w'), indent=1); print(json.dumps(R, indent=1))
