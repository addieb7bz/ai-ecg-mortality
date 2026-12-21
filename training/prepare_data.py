"""Build the training inputs from the public CODE-15% download (https://doi.org/10.5281/zenodo.4916206).

  CODE15_DIR=/path/to/code15 RUN_DIR=./runs python prepare_data.py

Reads  CODE15_DIR/exams.csv, CODE15_DIR/exams_part*.hdf5 ('exam_id', 'tracings' (N, 4096, 12), 400 Hz)
       data/code15_split_labels.csv.gz (this repo): the 341,151 exams used, in training row order, with the 1-year
       selection label (label_1y) and the validation fold (1-5) of StratifiedKFold(5, shuffle=True, random_state=42)
Writes RUN_DIR/code15_10s_f16.npy   (N, 12, 4096) full 10 s ECGs, float16
       RUN_DIR/code15_f16.npy       (N, 12, 4096) 2.5 s printout format (ai_ecg.printout_from_10s), float16
       RUN_DIR/targets.npz          survival targets Y (7 horizons), yu (label_1y), pid, isfirst, exam_id
       CODE15_DIR/exams_excluded.csv  exams.csv restricted to the exams used (read by the training scripts for age)

Survival targets for horizons 30 d, 90 d, 6 mo, 1 y, 2 y, 3 y, 5 y: 1 = death certainly <= h, 0 = follow-up or death
certainly > h, NaN = unknown. First exams of a patient (with timey) are exact; for later exams (no timey) the residual time
is bounded using the integer age gap to the first exam (offset in (gap-1, gap+1)).
"""
import glob, os, sys
import h5py
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ai_ecg.model import printout_from_10s

C = os.environ.get('CODE15_DIR', './data') + '/'
D = os.environ.get('RUN_DIR', './runs') + '/'
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(D, exist_ok=True)

sp = pd.read_csv(os.path.join(HERE, '..', 'data', 'code15_split_labels.csv.gz'))
ids = sp.exam_id.values.astype(int); N = len(ids)
pos = {e: i for i, e in enumerate(ids)}

# ---- ECG caches ----
X10 = np.lib.format.open_memmap(D + 'code15_10s_f16.npy', mode='w+', dtype=np.float16, shape=(N, 12, 4096))
X25 = np.lib.format.open_memmap(D + 'code15_f16.npy', mode='w+', dtype=np.float16, shape=(N, 12, 4096))
found = 0
for f in sorted(glob.glob(C + 'exams_part*.hdf5')):
    with h5py.File(f, 'r') as h:
        e = h['exam_id'][:]; t = h['tracings']
        for a in range(0, len(e), 500):
            b = min(len(e), a + 500); d = np.array([pos.get(int(x), -1) for x in e[a:b]]); k = d >= 0
            if k.any():
                x = np.transpose(t[a:b][k], (0, 2, 1)).astype(np.float32)
                X10[d[k]] = x.astype(np.float16); X25[d[k]] = printout_from_10s(x).astype(np.float16); found += int(k.sum())
    print(f, 'exams found so far', found, flush=True)
assert found == N, 'only %d of %d exams found' % (found, N)
X10.flush(); X25.flush()

# ---- targets ----
HZ = np.array([30 / 365.25, 90 / 365.25, 0.5, 1, 2, 3, 5]); NH = len(HZ)
ex = pd.read_csv(C + 'exams.csv').set_index('exam_id').loc[ids].reset_index()
ex.to_csv(C + 'exams_excluded.csv', index=False)
e = ex[['exam_id', 'patient_id', 'age', 'death', 'timey']]
first = e[e.timey.notna()].drop_duplicates('patient_id').set_index('patient_id')
T = e.patient_id.map(first.timey).values; E = e.patient_id.map(first.death).astype(float).values; A0 = e.patient_id.map(first.age).values
isfirst = e.timey.notna().values
off = np.where(isfirst, 0.0, e.age.values - A0)
lo = np.where(isfirst, T, T - off - 1); hi = np.where(isfirst, T, np.minimum(T, T - off + 1))
Y = np.full((N, NH), np.nan, np.float32)
for k, h in enumerate(HZ):
    dead = (E == 1) & (hi <= h); alive = lo > h
    Y[dead, k] = 1; Y[alive & ~dead, k] = 0
Y[np.isnan(T)] = np.nan
np.savez(D + 'targets.npz', Y=Y, yu=sp.label_1y.values.astype(np.float32), pid=e.patient_id.values, isfirst=isfirst, exam_id=ids)
print('done:', N, 'exams;', int(isfirst.sum()), 'first exams')
