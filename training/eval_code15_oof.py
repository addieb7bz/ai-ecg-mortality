"""CODE-15 out-of-fold results on the 5 validation splits (each exam scored by the fold model that did not train on it).

Models: reference (the 2.5 s model of our earlier pipeline), combined, student, student + combined.
Each fold model's score is z-scored within its validation fold; student + combined = mean of the two z-scores.
Labels
  label_1y  : the 1-year label used for model selection (all 341,151 exams)
  d30, d1y  : death within 30 days / 1 year after the exam, first exams with known follow-up (timey)
'+ age' = logistic regression on [score, age_z, age_z^2], cross-fitted (5-fold, grouped by patient).
95% CIs: 500 bootstrap replicates resampling patients.
Usage: RUN_DIR=... CODE15_DIR=... python eval_code15_oof.py   -> RUN_DIR/code15_oof_results.md
"""
import os
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

D = os.environ.get('RUN_DIR', './runs/') + '/'
C = os.environ.get('CODE15_DIR', './data/') + '/'
z = np.load(D + 'targets.npz'); Y, yu, pid, isfirst, eid = z['Y'], z['yu'], z['pid'], z['isfirst'], z['exam_id']
N = len(yu)
age = pd.read_csv(C + 'exams_excluded.csv', usecols=['exam_id', 'age']).set_index('exam_id').loc[eid].age.values.astype(float)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.arange(N), yu))
zs = lambda v: (v - v.mean(0)) / v.std(0)


def oof(fn):
    out = None
    for k, (_, va) in enumerate(folds, 1):
        s = np.load(D + fn % k).astype(np.float64)
        s = s[:, None] if s.ndim == 1 else s
        assert len(s) == len(va), fn % k
        out = np.full((N, s.shape[1]), np.nan) if out is None else out
        out[va] = zs(s)
    return out


ref = oof('diag_ref_f%d/val_pred_mask0.npy')[:, 0]
com = oof('diag_survage_f%d/val_surv7_mask0.npy')
stu = oof('distill_student_f%d/val_surv7_mask0.npy')
sc = (com + stu) / 2
first = isfirst & np.isfinite(Y[:, 0])
first1 = isfirst & np.isfinite(Y[:, 3])
ROWS = [('label_1y (all exams)', np.ones(N, bool), yu, 3),
        ('d30 (first exams), 30-d output', first, Y[:, 0], 0),
        ('d30 (first exams), 1-y output', first, Y[:, 0], 3),
        ('d1y (first exams), 1-y output', first1, Y[:, 3], 3),
        ('d1y (first exams), 30-d output', first1, Y[:, 3], 0)]


def plus_age(s, y, g, a):
    az = (a - a.mean()) / a.std()
    X = np.column_stack([az, az ** 2]) if s is None else np.column_stack([s, az, az ** 2])
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def row(r):
    name, m, y, c = r
    y = y[m].astype(int); g = pid[m]; a = age[m]
    S = {'Reference': ref[m], 'Combined': com[m, c], 'Student': stu[m, c], 'Student + combined': sc[m, c]}
    SA = {k: plus_age(v, y, g, a) for k, v in S.items()}
    agealone = A(y, plus_age(None, y, g, a))
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(11)
    boot = {k: [] for k in ['sc-com', 'sc-stu', 'sc-ref', 'sca-coma', 'sca-refa']}
    for _ in range(500):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv]
        f = lambda s: A(y, s, sample_weight=w)
        b = {k: f(v) for k, v in S.items()}; ba = {k: f(v) for k, v in SA.items()}
        boot['sc-com'].append(b['Student + combined'] - b['Combined']); boot['sc-stu'].append(b['Student + combined'] - b['Student'])
        boot['sc-ref'].append(b['Student + combined'] - b['Reference'])
        boot['sca-coma'].append(ba['Student + combined'] - ba['Combined']); boot['sca-refa'].append(ba['Student + combined'] - ba['Reference'])
    ci = lambda d, pt: f"{pt:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"
    al = {k: A(y, v) for k, v in S.items()}; aa = {k: A(y, v) for k, v in SA.items()}
    return (f"| {name} | {len(y):,} | {int(y.sum()):,} | " + ' | '.join(f"{al[k]:.4f} / {aa[k]:.4f}" for k in S) + f" | {agealone:.4f} | "
            + f"{ci(boot['sc-com'], al['Student + combined'] - al['Combined'])} | {ci(boot['sc-ref'], al['Student + combined'] - al['Reference'])} | "
            + f"{ci(boot['sca-coma'], aa['Student + combined'] - aa['Combined'])} |")


if __name__ == '__main__':
    with Pool(len(ROWS)) as pool:
        lines = pool.map(row, ROWS)
    hdr = ['# CODE-15 validation splits (out-of-fold, 5 folds, 341,151 exams / 233,647 first exams): AUROC alone / with age',
           '', 'Each cell: score alone / score + age (cross-fitted logistic regression). 95% CI: 500 patient-level bootstrap replicates.', '',
           '| Label | n | Deaths | Reference | Combined | Student | Student + combined | Age alone | S+C - combined (alone) | S+C - reference (alone) | S+C - combined (+ age) |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    txt = '\n'.join(hdr + lines) + '\n'
    open(D + 'code15_oof_results.md', 'w').write(txt); print(txt)
