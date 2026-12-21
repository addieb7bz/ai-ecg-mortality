"""Model for the serial-ECG analysis: 1-year mortality, trained only on the 169,177 CODE-15 patients with a single ECG.

  RUN_DIR=... ECGFM_CKPT=... python training/single_ecg.py        -> RUN_DIR/single_ecg_model.pt

Needs training/prepare_data.py outputs. Validation patients: data/single_ecg_val_ids.csv.
"""
import math, os, sys, time
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from ai_ecg.model import ecgfm_checkpoint
D = os.environ.get('RUN_DIR', './runs') + '/'


class SingleECGNet(nn.Module):
    def __init__(self):
        super().__init__()
        from fairseq_signals.models import build_model_from_checkpoint
        self.enc = build_model_from_checkpoint(ecgfm_checkpoint())
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        out = self.enc(source=x, mask=False); z = out[next(k for k in ['features', 'encoder_out', 'x'] if k in out)]
        return self.head((z[0] if isinstance(z, (list, tuple)) else z).mean(1).float()).squeeze(-1)


def split():
    """Rows (training order) of the training and validation patients, and the 1-year label."""
    t = np.load(D + 'targets.npz'); n = pd.Series(t['pid']).map(pd.Series(t['pid']).value_counts()).values
    val = np.isin(t['exam_id'], pd.read_csv(os.path.join(HERE, '..', 'data', 'single_ecg_val_ids.csv')).exam_id.values); one = t['isfirst'] & (n == 1)
    return np.where(one & ~val)[0], np.where(one & val)[0], t['yu'].astype(np.float32)


class ECGs(torch.utils.data.Dataset):
    def __init__(self, rows, y, train): self.rows, self.y, self.train, self.X = rows, y, train, np.load(D + 'code15_f16.npy', mmap_mode='r')
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        x = np.array(self.X[self.rows[i]], dtype=np.float32)
        if self.train: x = np.roll(x, np.random.randint(-200, 201), axis=-1) * np.random.uniform(0.9, 1.1)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.tensor(self.y[self.rows[i]])


if __name__ == '__main__':
    torch.manual_seed(0); np.random.seed(0); tr, va, y = split(); EPOCHS = 2; print('train', len(tr), 'validation', len(va))
    dl = torch.utils.data.DataLoader(ECGs(tr, y, True), batch_size=32, shuffle=True, num_workers=10, drop_last=True, pin_memory=True)
    vl = torch.utils.data.DataLoader(ECGs(va, y, False), batch_size=96, num_workers=10)
    net = SingleECGNet().cuda(); steps = EPOCHS * len(dl); warm = len(dl) // 10; best = -1; t0 = time.time()
    opt = torch.optim.AdamW([{'params': net.enc.parameters(), 'lr': 2e-5}, {'params': net.head.parameters(), 'lr': 5e-4}], weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    scaler = torch.cuda.amp.GradScaler(); loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(1, EPOCHS + 1):
        net.train()
        for x, t in dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = loss_fn(net(x.cuda(non_blocking=True)), t.cuda())
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        net.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): p = np.concatenate([net(x.cuda()).float().cpu().numpy() for x, _ in vl])
        auc = roc_auc_score(y[va], p); print('epoch %d validation AUROC %.4f (%.0f min)' % (ep, auc, (time.time() - t0) / 60), flush=True)
        if auc > best: best = auc; torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, D + 'single_ecg_model.pt')
