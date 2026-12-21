"""Score ECGs with the student + combined AI-ECG mortality ensemble.

  python predict.py --weights weights/ --input ecgs.npy --out scores.csv [--format 10s] [--device cuda]

Input: .npy array (N, 12, 4096), leads I, II, III, aVR, aVL, aVF, V1-V6, 400 Hz, millivolts.
  --format 2.5s (default): already in the 2.5 s printout format (each short lead at samples 1536-2559, lead II 10 s)
  --format 10s: full 10 s ECGs, converted to the printout format first
"""
import argparse
import numpy as np
import torch
from ai_ecg import HORIZONS, ensemble, load_models, printout_from_10s

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--input', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--format', choices=['2.5s', '10s'], default='2.5s')
ap.add_argument('--ecgfm', default=None, help='local ECG-FM checkpoint (default: download wanglab/ecg-fm)')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
a = ap.parse_args()

x = np.load(a.input).astype(np.float32)
assert x.ndim == 3 and x.shape[1:] == (12, 4096), 'expected (N, 12, 4096), got %s' % (x.shape,)
if a.format == '10s':
    x = printout_from_10s(x)
r = ensemble(load_models(a.weights, ecgfm=a.ecgfm, device=a.device), x)
cols = ['escore'] + ['score_' + h for h in HORIZONS] + ['prob_' + h for h in HORIZONS]
np.savetxt(a.out, np.hstack([r['escore'][:, None], r['score'], r['prob']]), delimiter=',', header=','.join(cols), comments='', fmt='%.6f')
print('wrote', a.out, '- escore is the score used in the paper (0-100)')
