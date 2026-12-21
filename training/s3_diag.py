
# Diagnostic on the baseline split (StratifiedKFold(5,shuffle,42) over exams). 2.5 s stage of the baseline recipe, warm start from the
# baseline 10 s fold model. One change per arm: ref (score baseline 2.5 s model) | bce (repro) | surv (timey multi-horizon) | age (aux age target).
import sys, os, json, time, argparse, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from fairseq_signals.models import build_model_from_checkpoint
ap=argparse.ArgumentParser(); ap.add_argument('--arm',choices=['ref','bce','surv','age','survage'],required=True); ap.add_argument('--fold',type=int,default=1)
ap.add_argument('--epochs',type=int,default=5); ap.add_argument('--age_w',type=float,default=0.1); ap.add_argument('--seed',type=int,default=42)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
B=os.environ.get('CODE15_DIR','./data')+'/'; D=os.environ.get('RUN_DIR','./runs')+'/'; OUT=D+f'diag_{a.arm}_f{a.fold}/'; os.makedirs(OUT,exist_ok=True)
z=np.load(D+'targets.npz'); Y=z['Y']; yu=z['yu']; isfirst=z['isfirst']; H1=3; NH=Y.shape[1]
age=pd.read_csv(B+'exams_excluded.csv',usecols=['exam_id','age']).set_index('exam_id').loc[z['exam_id']].age.values.astype(np.float32); agez=(age-age.mean())/age.std()
tr,va=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.arange(len(yu)),yu))[a.fold-1]
X=np.load(D+'code15_f16.npy',mmap_mode='r')
class DS(torch.utils.data.Dataset):
    def __init__(s,idx): s.i=idx
    def __len__(s): return len(s.i)
    def __getitem__(s,j):
        r=s.i[j]; return torch.from_numpy(np.array(X[r],dtype=np.float32)), torch.from_numpy(np.nan_to_num(Y[r],nan=-1.0)), torch.tensor(yu[r]), torch.tensor(agez[r])
def loader(idx,train,bs=32): return torch.utils.data.DataLoader(DS(idx),batch_size=bs,shuffle=train,num_workers=8,drop_last=False,pin_memory=True)
FM=os.environ.get('ECGFM_CKPT','mimic_iv_ecg_physionet_pretrained.pt')
def feats(base,x,mask):
    out=base(source=x,mask=mask); v=out[next(k for k in ['features','encoder_out','x'] if k in out)]
    if isinstance(v,(list,tuple)): v=v[0]
    return v.mean(1)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.base_model=build_model_from_checkpoint(FM); s.classifier=nn.Linear(768,1)
        import types; _am=type(s.base_model).apply_mask
        s.base_model.apply_mask=types.MethodType(lambda self,x,*q,**k: _am(self,x.float(),*q,**k), s.base_model)   # mask_emb is fp32; AMP features are fp16
        if a.arm in ('surv','survage'):
            s.surv=nn.Linear(768,NH); nn.init.normal_(s.surv.weight,std=0.001); nn.init.constant_(s.surv.bias,-5.0)
        if a.arm in ('age','survage'): s.agehead=nn.Linear(768,1)
    def forward(s,x,mask):
        h=feats(s.base_model,x,mask).float(); o={'bce':s.classifier(h).squeeze(-1)}
        if a.arm in ('surv','survage'):
            with torch.autocast('cuda',enabled=False):
                cum=torch.cumsum(nn.functional.softplus(s.surv(h).float()),1); o['surv']=torch.log((-torch.expm1(-cum)).clamp_min(1e-7))+cum
        if a.arm in ('age','survage'): o['age']=s.agehead(h).squeeze(-1)
        return o
def score(o): return o['surv'][:,H1] if a.arm in ('surv','survage') else o['bce']
dev='cuda'; net=Net()
init=os.environ.get('INIT_REF_DIR' if a.arm=='ref' else 'INIT10S_DIR','./init10s')+f'/best_model_fold_{a.fold}.pth'
sd=torch.load(init,map_location='cpu',weights_only=True); sd=sd.get('model_state_dict',sd); sd={k.removeprefix('module.'):v for k,v in sd.items()}
print('init',init,net.load_state_dict(sd,strict=False),flush=True); net=net.to(dev)
def evaluate(mask):
    net.eval(); P=[]
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
        for x,_,_,_ in loader(va,False,128): P.append(score(net(x.to(dev),mask)).float().cpu().numpy())
    P=np.concatenate(P); vf=isfirst[va]&np.isfinite(Y[va,H1])
    return P, dict(auc_userlabel=roc_auc_score(yu[va],P), ap_userlabel=average_precision_score(yu[va],P), auc_1y_first=roc_auc_score(Y[va][vf,H1],P[vf]))
def log(rec):
    print(rec,flush=True); open(OUT+'history.jsonl','a').write(json.dumps(rec)+'\n')
if a.arm=='ref':
    for m in [True,False]: P,r=evaluate(m); np.save(OUT+f'val_pred_mask{int(m)}.npy',P); log(dict(arm='ref',mask=m,**r))
    sys.exit()
opt=torch.optim.Adam(net.parameters(),lr=1e-5)
if a.arm in ('surv','age','survage'):
    hp=[p for n,p in net.named_parameters() if n.startswith(('surv','agehead'))]; bp=[p for n,p in net.named_parameters() if not n.startswith(('surv','agehead'))]
    opt=torch.optim.Adam([{'params':bp,'lr':1e-5},{'params':hp,'lr':1e-4}])
sc=torch.cuda.amp.GradScaler(); best=-1; t0=time.time()
for ep in range(1,a.epochs+1):
    net.train(); tl=n=0
    for i,(x,y,yb,ag) in enumerate(loader(tr,True)):
        x,y,yb,ag=x.to(dev,non_blocking=True),y.to(dev),yb.to(dev),ag.to(dev); opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16): o=net(x,True)      # baseline recipe: default mask=True during training
        if a.arm in ('surv','survage'):
            m=(y>=0).float(); l=(nn.functional.binary_cross_entropy_with_logits(o['surv'],y.clamp_min(0),reduction='none')*m).sum()/m.sum().clamp_min(1)
        else:
            l=nn.functional.binary_cross_entropy_with_logits(o['bce'].float(),yb)
        if a.arm in ('age','survage'): l=l+a.age_w*nn.functional.mse_loss(o['age'].float(),ag)
        if not torch.isfinite(l): raise FloatingPointError('nan')
        sc.scale(l).backward(); sc.step(opt); sc.update(); tl+=l.item(); n+=1
        if i%2000==0: print(f'ep{ep} it{i} loss {tl/n:.4f} {(time.time()-t0)/60:.1f}min',flush=True)
    P1,r1=evaluate(True); P0,r0=evaluate(False)
    log(dict(arm=a.arm,epoch=ep,loss=tl/n,**{k+'_mask1':v for k,v in r1.items()},**{k+'_mask0':v for k,v in r0.items()},min=(time.time()-t0)/60))
    if r1['auc_userlabel']>best:      # same selection rule as the baseline training notebook (val AUC with default masking)
        best=r1['auc_userlabel']; torch.save({k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},OUT+'best.pt'); np.save(OUT+'val_pred_mask0.npy',P0)
print('DONE',a.arm,'best val (mask on)',best,flush=True)
