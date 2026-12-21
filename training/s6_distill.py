
# 10 s -> 2.5 s teacher-student distillation, keeping the combined targets (multi-horizon survival + 0.1 x age).
#   python s6_distill.py --stage gap     --fold k   # baseline 10 s fold model on 10 s and 2.5 s validation ECGs (size of the gap)
#   python s6_distill.py --stage teacher --fold k   # combined model trained on FULL 10 s ECGs (init: baseline 10 s fold model)
#   python s6_distill.py --stage student --fold k   # 2.5 s model (init: teacher) + feature and soft-label distillation from the
#                                                   #   frozen teacher seeing the 10 s version of the same exam + printout augmentation
# Same split, optimizer, masking, epochs and best-epoch rule as s3_diag.py (the baseline recipe).
# 2.5 s layout (verified exactly): ECG_mod[lead, 1536:2560] = ECG10[lead, s:s+1024], s = 614 (I, III), 1024 (aVR, aVL, aVF),
# 2048 (V1-V3), 2457 (V4-V6); lead II = full 10 s; zeros elsewhere.
import sys, os, json, time, argparse, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from fairseq_signals.models import build_model_from_checkpoint
#   python s6_distill.py --stage teacher2 --fold k  # teacher variant: cosine LR decay over 2 epochs, validation every quarter epoch
#   student uses --teacher auto (default): whichever of teacher / teacher2 has the higher best validation AUROC (masking on)
ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['gap','teacher','teacher2','student'],required=True); ap.add_argument('--fold',type=int,default=1)
ap.add_argument('--teacher',choices=['auto','teacher','teacher2'],default='auto'); ap.add_argument('--evals_per_epoch',type=int,default=4)
ap.add_argument('--epochs',type=int,default=5); ap.add_argument('--age_w',type=float,default=0.1); ap.add_argument('--feat_w',type=float,default=1.0)
ap.add_argument('--kd_w',type=float,default=0.5); ap.add_argument('--aug_p',type=float,default=0.5); ap.add_argument('--shift',type=int,default=400); ap.add_argument('--seed',type=int,default=42)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
B=os.environ.get('CODE15_DIR','./data')+'/'; D=os.environ.get('RUN_DIR','./runs')+'/'
TOUT=D+f'distill_teacher_f{a.fold}/'; T2OUT=D+f'distill_teacher2_f{a.fold}/'; SOUT=D+f'distill_student_f{a.fold}/'
def tbest(p):
    f=p+'history.jsonl'
    return max(json.loads(l)['auc_userlabel_mask1'] for l in open(f)) if os.path.exists(f) and os.path.exists(p+'best.pt') else -1.0
def pick_teacher():
    if a.teacher!='auto': return TOUT if a.teacher=='teacher' else T2OUT
    return T2OUT if tbest(T2OUT)>tbest(TOUT) else TOUT
z=np.load(D+'targets.npz'); Y=z['Y']; yu=z['yu']; isfirst=z['isfirst']; H1=3; NH=Y.shape[1]
age=pd.read_csv(B+'exams_excluded.csv',usecols=['exam_id','age']).set_index('exam_id').loc[z['exam_id']].age.values.astype(np.float32); agez=(age-age.mean())/age.std()
tr,va=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.arange(len(yu)),yu))[a.fold-1]
X25=np.load(D+'code15_f16.npy',mmap_mode='r'); X10=np.load(D+'code15_10s_f16.npy',mmap_mode='r')
GROUPS=[([0,2],614),([3,4,5],1024),([6,7,8],2048),([9,10,11],2457)]
def printout(x10,rng,shift):
    out=np.zeros_like(x10); out[1]=x10[1]
    for leads,s in GROUPS:
        o=int(np.clip(s+rng.integers(-shift,shift+1),0,4096-1024)); out[leads,1536:2560]=x10[leads,o:o+1024]
    return out
class DS(torch.utils.data.Dataset):
    def __init__(s,idx,mode,train): s.i=idx; s.mode=mode; s.train=train
    def __len__(s): return len(s.i)
    def __getitem__(s,j):
        r=s.i[j]; x10=np.array(X10[r],dtype=np.float32)
        if s.mode=='10s': x=x10
        else:
            rng=np.random.default_rng()
            x=printout(x10,rng,a.shift) if (s.train and rng.random()<a.aug_p) else np.array(X25[r],dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(x10), torch.from_numpy(np.nan_to_num(Y[r],nan=-1.0)), torch.tensor(yu[r]), torch.tensor(agez[r])
def loader(idx,mode,train,bs=32): return torch.utils.data.DataLoader(DS(idx,mode,train),batch_size=bs,shuffle=train,num_workers=8,drop_last=False,pin_memory=True)
FM=os.environ.get('ECGFM_CKPT','mimic_iv_ecg_physionet_pretrained.pt')
def feats(base,x,mask):
    out=base(source=x,mask=mask); v=out[next(k for k in ['features','encoder_out','x'] if k in out)]
    if isinstance(v,(list,tuple)): v=v[0]
    return v.mean(1)
class Net(nn.Module):                     # identical parameter names to s3_diag.py --arm survage
    def __init__(s):
        super().__init__(); s.base_model=build_model_from_checkpoint(FM); s.classifier=nn.Linear(768,1)
        import types; _am=type(s.base_model).apply_mask
        s.base_model.apply_mask=types.MethodType(lambda self,x,*q,**k: _am(self,x.float(),*q,**k), s.base_model)
        s.surv=nn.Linear(768,NH); nn.init.normal_(s.surv.weight,std=0.001); nn.init.constant_(s.surv.bias,-5.0); s.agehead=nn.Linear(768,1)
    def forward(s,x,mask):
        h=feats(s.base_model,x,mask).float(); o={'h':h,'bce':s.classifier(h).squeeze(-1),'age':s.agehead(h).squeeze(-1)}
        with torch.autocast('cuda',enabled=False):
            cum=torch.cumsum(nn.functional.softplus(s.surv(h).float()),1); o['surv']=torch.log((-torch.expm1(-cum)).clamp_min(1e-7))+cum
        return o
dev='cuda'
def load_user10(net):
    sd=torch.load(os.environ.get('INIT10S_DIR','./init10s')+f'/best_model_fold_{a.fold}.pth',map_location='cpu',weights_only=True)
    sd=sd.get('model_state_dict',sd); sd={k.removeprefix('module.'):v for k,v in sd.items()}; print('init baseline 10s',net.load_state_dict(sd,strict=False),flush=True)
def load_pt(net,p): net.load_state_dict({k:v.float() for k,v in torch.load(p,weights_only=True).items()}); print('init',p,flush=True)
def evaluate(net,mode,mask,key):
    net.eval(); P=[]
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
        for x,_,_,_,_ in loader(va,mode,False,128):
            o=net(x.to(dev),mask); P.append((o['surv'][:,H1] if key=='surv' else o['bce']).float().cpu().numpy())
    P=np.concatenate(P); vf=isfirst[va]&np.isfinite(Y[va,H1])
    return P, dict(auc_userlabel=roc_auc_score(yu[va],P), ap_userlabel=average_precision_score(yu[va],P), auc_1y_first=roc_auc_score(Y[va][vf,H1],P[vf]))
def log(OUT,rec): print(rec,flush=True); open(OUT+'history.jsonl','a').write(json.dumps(rec)+'\n')

if a.stage=='gap':
    OUT=D+f'distill_gap_f{a.fold}/'; os.makedirs(OUT,exist_ok=True); net=Net(); load_user10(net); net=net.to(dev)
    for mode in ['10s','2p5s']:
        for m in [True,False]: _,r=evaluate(net,mode,m,'bce'); log(OUT,dict(model='baseline_10s_fold_model',data=mode,mask=m,**r))
    sys.exit()

# ---- training (teacher on 10 s, or student on 2.5 s with distillation) ----
OUT={'teacher':TOUT,'teacher2':T2OUT,'student':SOUT}[a.stage]; os.makedirs(OUT,exist_ok=True); mode='2p5s' if a.stage=='student' else '10s'
if a.stage=='teacher2' and '--epochs' not in sys.argv: a.epochs=2
net=Net()
if a.stage in ('teacher','teacher2'): load_user10(net)
else: TP=pick_teacher(); print('teacher used:',TP,'best val',tbest(TP),flush=True); load_pt(net,TP+'best.pt')
net=net.to(dev)
if a.stage=='student':
    teacher=Net(); load_pt(teacher,TP+'best.pt'); teacher=teacher.to(dev).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
hp=[p for n,p in net.named_parameters() if n.startswith(('surv','agehead'))]; bp=[p for n,p in net.named_parameters() if not n.startswith(('surv','agehead'))]
opt=torch.optim.Adam([{'params':bp,'lr':1e-5},{'params':hp,'lr':1e-5 if a.stage=='student' else 1e-4}])
sc=torch.cuda.amp.GradScaler(); best=-1; t0=time.time(); fvar=None
TL=loader(tr,mode,True); NB=len(TL); QP={int(NB*q/a.evals_per_epoch) for q in range(1,a.evals_per_epoch)}
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: 0.5*(1+np.cos(np.pi*min(s,NB*a.epochs)/(NB*a.epochs)))) if a.stage=='teacher2' else None
def sub_eval(ep,frac,tl,n):           # teacher2: mid-epoch validation (masking on, the selection rule), best checkpoint kept
    global best
    P1,r1=evaluate(net,mode,True,'surv'); log(OUT,dict(stage=a.stage,epoch=round(ep-1+frac,2),loss=tl/max(n,1),**{k+'_mask1':v for k,v in r1.items()},min=(time.time()-t0)/60))
    if r1['auc_userlabel']>best: best=r1['auc_userlabel']; torch.save({k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},OUT+'best.pt')
    net.train()
for ep in range(1,a.epochs+1):
    net.train(); tl=n=0
    for i,(x,x10,y,yb,ag) in enumerate(TL):
        if a.stage=='teacher2' and i in QP: sub_eval(ep,i/NB,tl,n)
        x,y,ag=x.to(dev,non_blocking=True),y.to(dev),ag.to(dev); opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            o=net(x,True)                                            # baseline recipe: masking on during training
            if a.stage=='student':
                with torch.no_grad(): ot=teacher(x10.to(dev,non_blocking=True),False)
        m=(y>=0).float(); l=(nn.functional.binary_cross_entropy_with_logits(o['surv'],y.clamp_min(0),reduction='none')*m).sum()/m.sum().clamp_min(1)
        l=l+a.age_w*nn.functional.mse_loss(o['age'].float(),ag)
        if a.stage=='student':
            ht=ot['h'].float()
            if fvar is None: fvar=ht.var(0).mean().detach().clamp_min(1e-6)       # scale of teacher features, fixed after batch 1
            l=l+a.feat_w*((o['h']-ht)**2).mean()/fvar \
               +a.kd_w*nn.functional.binary_cross_entropy_with_logits(o['surv'],torch.sigmoid(ot['surv'].float()))   # soft labels on all 7 horizons
        if not torch.isfinite(l): raise FloatingPointError('nan')
        sc.scale(l).backward(); sc.step(opt); sc.update(); tl+=l.item(); n+=1
        if sched is not None: sched.step()
        if i%2000==0: print(f'ep{ep} it{i} loss {tl/n:.4f} {(time.time()-t0)/60:.1f}min',flush=True)
    P1,r1=evaluate(net,mode,True,'surv'); P0,r0=evaluate(net,mode,False,'surv')
    log(OUT,dict(stage=a.stage,epoch=ep,loss=tl/n,**{k+'_mask1':v for k,v in r1.items()},**{k+'_mask0':v for k,v in r0.items()},min=(time.time()-t0)/60))
    if r1['auc_userlabel']>best:
        best=r1['auc_userlabel']; torch.save({k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},OUT+'best.pt'); np.save(OUT+'val_pred_mask0.npy',P0)
print('DONE',a.stage,'best val (mask on)',best,flush=True)
