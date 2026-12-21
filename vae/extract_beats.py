"""Step 1. Median beats of the CODE-15 first exams with a known 1-year outcome, split 50/50 by patient into discovery / confirmation.

  CODE15_DIR=... RUN_DIR=... python vae/extract_beats.py

Needs training/prepare_data.py outputs and the out-of-fold outputs of the combined and student models in RUN_DIR
(diag_survage_f{k}/ and distill_student_f{k}/val_surv7_mask0.npy).
Writes RUN_DIR/vae/mbeats_f16.npy (N,12,280) and RUN_DIR/vae/meta.parquet.
Beat: window -250..+450 ms, PR baseline (-90..-40 ms) removed, median across beats.
"""
import numpy as np, pandas as pd, os
from sklearn.model_selection import StratifiedKFold
from scipy.signal import butter, filtfilt, find_peaks
B = os.environ.get('CODE15_DIR', './data') + '/'; D = os.environ.get('RUN_DIR', './runs') + '/'; OUT = D + 'vae/'; os.makedirs(OUT, exist_ok=True)
FS = 400; W0, W1 = -100, 180; R0 = -W0
t = np.load(D + 'targets.npz'); N = len(t['yu']); FO = np.zeros(N, int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.arange(N), t['yu']), 1): FO[va] = k
st = np.full(N, np.nan); co = np.full(N, np.nan)
for k in range(1, 6):
    va = np.where(FO == k)[0]; s_ = np.load(D + f'distill_student_f{k}/val_surv7_mask0.npy'); c_ = np.load(D + f'diag_survage_f{k}/val_surv7_mask0.npy')
    zf = lambda v: (v - v.mean()) / v.std(); st[va] = zf(s_[:, 3]); co[va] = zf(c_[:, 3])
score = (st + co) / 2
y1 = t['Y'][:, 3]; pid = t['pid']; first = t['isfirst']
ex = pd.read_csv(B + 'exams_excluded.csv', usecols=['exam_id', 'age', 'is_male', 'AF', 'LBBB', 'RBBB']).set_index('exam_id').loc[t['exam_id']]
keep = np.unique(pid); disc = np.sort(np.random.default_rng(2026).choice(keep, len(keep) // 2, replace=False))   # 50/50 patient split, fixed seed
rows = np.where(first & np.isfinite(y1))[0]
m = pd.DataFrame(dict(row=rows, pid=pid[rows], half=np.where(np.isin(pid[rows], disc), 'discovery', 'confirmation'), score=score[rows], d1y=y1[rows],
                      age=ex.age.values[rows], male=ex.is_male.values[rows].astype(float), AF=ex.AF.values[rows].astype(float),
                      LBBB=ex.LBBB.values[rows].astype(float), RBBB=ex.RBBB.values[rows].astype(float)))
print('patients', m.half.value_counts().to_dict(), flush=True)
H = np.load(D + 'code15_10s_f16.npy', mmap_mode='r'); b, a = butter(2, [5 / 200, 30 / 200], 'band')
def mbeat(x):
    x = np.nan_to_num(x.astype(np.float32))
    if (x.std(1) == 0).any(): return None
    bp = np.abs(filtfilt(b, a, x, axis=1)); e = (bp / (bp.max(1, keepdims=True) + 1e-9)).sum(0)
    pk, _ = find_peaks(e, distance=int(0.3 * FS), height=0.4 * np.percentile(e, 99.5))
    if len(pk) < 4: return None
    l2 = filtfilt(b, a, x[1]); pk = np.array([p - 12 + np.argmax(np.abs(l2[max(p - 12, 0):p + 13])) for p in pk])
    rr = np.diff(pk) / FS; q = [p for p in pk if 36 - W0 <= p <= 4096 - W1]
    if len(q) < 2: return None
    mb = np.median(np.stack([x[:, s + W0:s + W1] - x[:, s - 36:s - 16].mean(1, keepdims=True) for s in q]), 0)
    sl_ = np.abs(np.diff(mb, axis=1)); sl_ = sl_ / (sl_[:, R0 - 40:R0 + 40].max(1, keepdims=True) + 1e-9)
    ee = np.convolve(sl_.sum(0), np.ones(5) / 5, 'same'); thr = 0.15 * ee[R0 - 40:R0 + 40].max(); l_ = h_ = R0
    while l_ > R0 - 60 and ee[l_] > thr: l_ -= 1
    while h_ < R0 + 80 and ee[h_] > thr: h_ += 1
    return mb, (60 / np.median(rr), np.std(rr) / np.mean(rr), (h_ - l_) / FS * 1000)
MB = np.zeros((len(m), 12, W1 - W0), np.float16); ok = np.zeros(len(m), bool); cov = np.full((len(m), 3), np.nan)
order = np.argsort(m.row.values)
for c in range(0, len(order), 2000):
    idx = order[c:c + 2000]; X = np.asarray(H[m.row.values[idx]])
    for j, i in enumerate(idx):
        r = mbeat(X[j])
        if r is not None and np.isfinite(r[0]).all() and np.abs(r[0]).max() < 60: MB[i] = r[0]; cov[i] = r[1]; ok[i] = True
    if c % 20000 == 0: print('ecgs', c + len(idx), flush=True)
m['HR'], m['RRcv'], m['QRSms'] = cov.T
m = m[ok].reset_index(drop=True); MB = MB[ok]
np.save(OUT + 'mbeats_f16.npy', MB); m.to_parquet(OUT + 'meta.parquet')
print('saved', MB.shape, m.half.value_counts().to_dict(), 'amp p99.9', float(np.percentile(np.abs(MB[:5000].astype(np.float32)), 99.9)), flush=True); print('DONE')
