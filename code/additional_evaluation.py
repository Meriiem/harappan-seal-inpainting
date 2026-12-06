"""Additional evaluation of compact image-inpainting methods.
Run with --help. Requires local image files and the listed Python packages.
"""
import argparse, csv, hashlib, itertools, json, math, os, random, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from skimage.metrics import structural_similarity
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

SIZE=256
TYPES=('corner','edge','multi')
BANDS=((.15,.25),(.25,.35),(.35,.50))
LAMA_URL='https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def stable_seed(*args):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:4],'little')

def gray(path):
    with Image.open(path) as im: return np.asarray(im.convert('L').resize((SIZE,SIZE),Image.Resampling.BILINEAR),np.float32)/255

def gray_of(x):
    return x if x.ndim==2 else np.sum(x*np.array([.299,.587,.114],np.float32),axis=-1)

def warm(x):
    # New luminance-preserving deterministic warm mapping, not the historical mapping.
    a=x*(1-x); r=x+.12*a; b=x-.20*a; g=x-(.299*.12-.114*.20)/.587*a
    return np.stack([r,g,b],-1).astype(np.float32)

def phash(x):
    a=cv2.dct(cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA))[:8,:8].flatten()[1:]
    return (a>np.median(a)).astype(np.uint8)

def load_manifest(path, root, check_split=True):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    req=['image_id','group_id','image_path','source_volume','source_page','source_object_id','view_type','split','rights_note']
    if any(k not in df for k in req): raise ValueError('Required columns: '+','.join(req))
    if df.empty or (df[[k for k in req if k!='split' or check_split]]=='').any().any(): raise ValueError('Fill manifest fields; use explicit unknown for missing provenance.')
    if not df.image_id.str.fullmatch(r'[A-Za-z0-9_.-]+').all():raise ValueError('image_id must be a safe alphanumeric ID')
    if df.image_id.duplicated().any(): raise ValueError('Duplicate image IDs')
    if not set(df.view_type)<= {'seal','impression','other','unknown'}: raise ValueError('Invalid view_type')
    if check_split and not set(df.split)<= {'train','val','test'}: raise ValueError('Invalid split')
    if check_split and df.groupby('group_id').split.nunique().max()>1: raise ValueError('Visual-group leakage across splits')
    df['local_path']=[str(Path(root)/p) for p in df.image_path]
    for p in df.local_path:
        if not Path(p).is_file(): raise FileNotFoundError(p)
    return df

def audit(df, out):
    # Exact and perceptual hashes only flag candidates; never assume same object on visual resemblance alone.
    x=[gray(p) for p in df.local_path]; h=[phash(a) for a in x]
    sha=[hashlib.sha256(np.rint(a*255).astype(np.uint8).tobytes()).hexdigest() for a in x]
    rows=[]
    for i in range(len(x)):
        for j in range(i):
            d=int(np.count_nonzero(h[i]!=h[j])); exact=sha[i]==sha[j]
            if exact or d<=6:
                a,b=df.iloc[i],df.iloc[j]
                rows.append(dict(image_a=a.image_id,image_b=b.image_id,group_a=a.group_id,group_b=b.group_id,split_a=a.split,split_b=b.split,exact=exact,phash_distance=d))
    pd.DataFrame(rows,columns=['image_a','image_b','group_a','group_b','split_a','split_b','exact','phash_distance']).to_csv(out/'duplicate_candidates.csv',index=False)
    bad=[r for r in rows if r['split_a']!=r['split_b']]
    if bad: raise ValueError('Cross-split visual duplicate candidate: revise grouping')
    return len(rows)

def assign_splits(df,seed=42):
    ids=sorted(df.group_id.unique()); r=np.random.default_rng(seed); r.shuffle(ids)
    if len(ids)<10: raise ValueError('At least 10 visual groups required for this split')
    a=int(.75*len(ids)); b=int(.85*len(ids)); groups={v:('train' if i<a else 'val' if i<b else 'test') for i,v in enumerate(ids)}
    df=df.copy(); df['split']=df.group_id.map(groups); return df

def fracture(kind, band, seed, size=SIZE):
    """Revised polynomial masks: 1 missing, 0 known. Exact realised band by rejection."""
    rng=np.random.default_rng(seed); lo,hi=band
    def edge(depth):
        t=np.linspace(0,1,size); ctrl=np.linspace(0,1,5); z=depth*(.7+.6*rng.random(5))
        y=np.polyval(np.polyfit(ctrl,z,int(rng.integers(3,5))),t)+rng.normal(0,.006,size)
        return np.arange(size)[:,None]<np.clip(y,0,1)[None,:]*size
    def corner(depth):
        t=np.linspace(0,1,size); ctrl=np.linspace(0,1,5)
        z=np.maximum(0,depth-ctrl*1.12)*(.85+.3*rng.random(5)); y=np.polyval(np.polyfit(ctrl,z,3),t)+rng.normal(0,.005,size)
        y=np.clip(y,0,1); y[t>min(1,depth/1.12+.035)]=0
        return np.arange(size)[:,None]<y[None,:]*size
    for _ in range(2000):
        target=rng.uniform(lo,hi)
        if kind=='edge': m=np.rot90(edge(target),int(rng.integers(4)))
        elif kind=='corner': m=np.rot90(corner(min(1.2,math.sqrt(2.24*target))),int(rng.integers(4)))
        elif kind=='multi':
            k=int(rng.integers(4)); m=np.rot90(edge(target*.52),k)|np.rot90(edge(target*.58),(k+int(rng.choice([1,2,3])))%4)
        else: raise ValueError(kind)
        k=int(rng.choice([3,5])); kernel=cv2.getStructuringElement(int(rng.choice([cv2.MORPH_ELLIPSE,cv2.MORPH_CROSS])),(k,k))
        m=m.astype(np.uint8); m=cv2.morphologyEx(m,int(rng.choice([cv2.MORPH_CLOSE,cv2.MORPH_OPEN])),kernel)
        m=(cv2.GaussianBlur(m.astype(np.float32),(3,3),0)>=.5).astype(np.uint8)
        f=m.mean()
        if lo<=f and (f<hi or hi==.50 and f<=hi): return m
    raise RuntimeError(f'Mask rejection exhausted: {kind} {band} {seed}')

def case_grid(df,seed):
    for row in df.itertuples(index=False):
        for kind,(lo,hi) in itertools.product(TYPES,BANDS):
            band=f'{round(lo*100)}-{round(hi*100)}'; key=f'{row.image_id}__{kind}__{band}'; ms=stable_seed(seed,row.image_id,kind,band)
            yield row,key,kind,band,ms,fracture(kind,(lo,hi),ms)

def shape_features(m):
    m=m.astype(np.uint8); n,labels=cv2.connectedComponents(m); contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    p=sum(cv2.arcLength(c,True) for c in contours); a=int(m.sum()); sides=sum(bool(x.any()) for x in [m[0,:],m[-1,:],m[:,0],m[:,-1]])
    return dict(area_fraction=float(m.mean()),components=n-1,border_sides=sides,compactness=(4*math.pi*a/p**2 if p else float('nan')))

class Conv(nn.Module):
    def __init__(self,a,b,d=1):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d),nn.GroupNorm(4,b),nn.SiLU())
    def forward(self,x):return self.net(x)
class RFA(nn.Module):
    def __init__(self,c):
        super().__init__(); self.br=nn.ModuleList([Conv(c,c,d) for d in (1,2,4)]); self.fuse=nn.Conv2d(c*3,c,1); self.att=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,max(4,c//4),1),nn.SiLU(),nn.Conv2d(max(4,c//4),c,1),nn.Sigmoid())
    def forward(self,x):
        h=self.fuse(torch.cat([b(x) for b in self.br],1)); return x+h*self.att(h)
class Gate(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.f=nn.Conv2d(a,b,3,padding=1); self.g=nn.Conv2d(a,b,3,padding=1)
    def forward(self,x):return F.silu(self.f(x))*torch.sigmoid(self.g(x))
class PConv(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.conv=nn.Conv2d(a,b,3,padding=1); self.register_buffer('ones',torch.ones(1,1,3,3))
    def forward(self,x,v):
        n=F.conv2d(v,self.ones,padding=1); u=(n>0).to(x.dtype); h=self.conv(x*v); bias=self.conv.bias[None,:,None,None]; h=((h-bias)*9/n.clamp_min(1)+bias)*u; return F.silu(h),u
class TinyUNet(nn.Module):
    """New compact controlled models, not the original implementations."""
    def __init__(self,c,kind):
        super().__init__(); self.kind=kind; self.c=c
        if kind=='pconv_lite':
            self.a=PConv(c,16);self.b=PConv(16,32);self.d=PConv(32,64);self.u=PConv(96,32);self.v=PConv(48,16)
        else:
            def block(a,b):
                return nn.Sequential(Conv(a,b),RFA(b)) if kind=='rfa_lite' else nn.Sequential(Gate(a,b),Gate(b,b)) if kind=='gated_lite' else nn.Sequential(Conv(a,b),Conv(b,b))
            self.a=block(c+1,16);self.b=block(16,32);self.d=block(32,64);self.u=block(96,32);self.v=block(48,16)
        self.out=nn.Conv2d(16,c,1)
    def forward(self,x,m):
        pool=lambda z:F.max_pool2d(z,2); up=lambda z:F.interpolate(z,scale_factor=2,mode='nearest')
        if self.kind=='pconv_lite':
            a,va=self.a(x,1-m); b,vb=self.b(pool(a),pool(va)); d,vd=self.d(pool(b),pool(vb)); u,vu=self.u(torch.cat([up(d),b],1),torch.maximum(up(vd),vb)); v,_=self.v(torch.cat([up(u),a],1),torch.maximum(up(vu),va))
        else:
            a=self.a(torch.cat([x,m],1));b=self.b(pool(a));d=self.d(pool(b));u=self.u(torch.cat([up(d),b],1));v=self.v(torch.cat([up(u),a],1))
        return torch.sigmoid(self.out(v))

def tensor(x):
    if x.ndim==2:x=x[...,None]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()
class TrainData(Dataset):
    def __init__(self,df,mode,seed,training):self.df=df.reset_index(drop=True);self.mode=mode;self.seed=seed;self.training=training;self.epoch=0
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]; x=gray(row.local_path); r=np.random.default_rng(stable_seed(self.seed,self.epoch,i)); k=TYPES[int(r.integers(3))];band=BANDS[int(r.integers(3))];m=fracture(k,band,int(r.integers(2**32)))
        # No flips: preserve script orientation. New protocol only.
        if self.training: x=np.clip((x-.5)*r.uniform(.9,1.1)+.5+r.uniform(-.1,.1),0,1).astype(np.float32)
        gt=tensor(warm(x) if self.mode=='rgb' else x); m=tensor(m); inp=gt*(1-m)+m
        return inp,m,gt

def train(df,kind,mode,seed,epochs,batch,out):
    seed_all(seed); model=TinyUNet(3 if mode=='rgb' else 1,kind).to(DEVICE); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    ck=out/'checkpoints'/f'{kind}_{mode}_seed{seed}.pt';ck.parent.mkdir(exist_ok=True)
    done=ck.with_suffix('.done.json'); fingerprint=manifest_hash(df)
    if ck.exists() and done.exists():
        obj=torch.load(ck,map_location='cpu',weights_only=True)
        if obj['epochs']!=epochs or obj['manifest_hash']!=fingerprint: raise ValueError(f'Existing checkpoint settings differ: {ck}')
        model.load_state_dict(obj['state']);return model.eval()
    tr=TrainData(df[df.split=='train'],mode,seed,True); va=TrainData(df[df.split=='val'],mode,42,False)
    if len(tr)==0 or len(va)==0:raise ValueError('Train and validation splits required')
    tl=DataLoader(tr,batch_size=batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed));vl=DataLoader(va,batch_size=batch,shuffle=False,num_workers=0)
    amp=DEVICE.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=amp); best=float('inf');history=[]
    resume=ck.with_suffix('.resume.pt'); start=0
    if resume.exists():
        st=torch.load(resume,map_location='cpu',weights_only=True)
        if st['manifest_hash']!=fingerprint or st['epochs']!=epochs or st['batch']!=batch: raise ValueError('Resume settings differ')
        model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scaler.load_state_dict(st['scaler']);tl.generator.set_state(st['loader_rng']);torch.set_rng_state(st['torch_rng'])
        if amp:torch.cuda.set_rng_state_all(st['cuda_rng'])
        start=st['next_epoch'];best=st['best'];history=st['history'];print('Resuming at epoch',start+1,flush=True)
    for ep in range(start,epochs):
        tr.epoch=ep;model.train(); losses=[]
        for x,m,g in tl:
            x,m,g=x.to(DEVICE),m.to(DEVICE),g.to(DEVICE);opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type,enabled=amp):
                p=model(x,m); err=(p-g).abs(); loss=(err*m).sum()/(m.sum()*g.shape[1])+0.1*(err*(1-m)).sum()/((1-m).sum()*g.shape[1])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(opt);scaler.update();losses.append(loss.item())
        model.eval();scores=[]
        with torch.inference_mode():
            for x,m,g in vl:
                x,m,g=x.to(DEVICE),m.to(DEVICE),g.to(DEVICE);p=model(x,m);scores.extend((((p-g).square()*m).sum((1,2,3))/(m.sum((1,2,3))*g.shape[1])).cpu().tolist())
        v=float(np.mean(scores));history.append(dict(epoch=ep+1,train_loss=float(np.mean(losses)),val_hole_mse=v)); print(kind,mode,seed,ep+1,v,flush=True)
        if v<best:
            best=v;torch.save(dict(state=model.state_dict(),epochs=epochs,manifest_hash=fingerprint,seed=seed,kind=kind,mode=mode),ck)
        tmp=resume.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),loader_rng=tl.generator.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if amp else [],next_epoch=ep+1,best=best,history=history,manifest_hash=fingerprint,epochs=epochs,batch=batch),tmp);tmp.replace(resume)
    pd.DataFrame(history).to_csv(out/f'train_{kind}_{mode}_{seed}.csv',index=False)
    model.load_state_dict(torch.load(ck,map_location=DEVICE,weights_only=True)['state']);done.write_text(json.dumps({'epochs':epochs,'manifest_hash':fingerprint}));resume.unlink(missing_ok=True);return model.eval()

def manifest_hash(df):
    h=hashlib.sha256(df[['image_id','group_id','split']].sort_values('image_id').to_csv(index=False).encode())
    for r in df.sort_values('image_id').itertuples(): h.update(Path(r.local_path).read_bytes())
    return h.hexdigest()

def psnr(mse):return float(-10*np.log10(max(float(mse),1e-12))) # cap 120 dB, record perfect separately
class Scorer:
    def __init__(self,use_lpips=True):
        self.net=None
        if use_lpips:
            import lpips
            self.net=lpips.LPIPS(net='alex',spatial=True).to(DEVICE).eval()
    @torch.inference_mode()
    def __call__(self,g,p,m):
        m=m.astype(bool); p=np.clip(p,0,1); c=np.where(m,p,g); e=(c-g)**2; mh=float(e[m].mean()); mg=float(e.mean()); s,sm=structural_similarity(g,c,data_range=1.,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True); v=m.copy();v[:5]=v[-5:]=False;v[:,:5]=v[:,-5:]=False
        res=dict(global_psnr=psnr(mg),hole_psnr=psnr(mh),global_ssim=float(s),hole_ssim=float(sm[v].mean()) if v.any() else np.nan,hole_mae=float(np.abs(c-g)[m].mean()),perfect_hole=mh==0,global_lpips=np.nan,hole_lpips=np.nan)
        if self.net is not None:
            a=tensor(g).repeat(3,1,1)[None].to(DEVICE)*2-1; b=tensor(c).repeat(3,1,1)[None].to(DEVICE)*2-1
            z=self.net(a,b)[0,0].cpu().numpy();res.update(global_lpips=float(z.mean()),hole_lpips=float(z[m].mean()))
        return res,c

def sync():
    if DEVICE.type=='cuda':torch.cuda.synchronize()
def predictor(kind,model=None,mode='gray'):
    def predict(g,m):
        if kind=='telea': return cv2.inpaint(np.rint(g*(1-m)*255).astype(np.uint8),m.astype(np.uint8),3,cv2.INPAINT_TELEA).astype(np.float32)/255
        if kind=='lama':
            x=tensor(np.repeat((g*(1-m))[...,None],3,axis=-1))[None].to(DEVICE); mask=tensor(m)[None].to(DEVICE); p=model(x,mask)[0].float().cpu().permute(1,2,0).numpy(); return gray_of(p)
        x=warm(g) if mode=='rgb' else g; t=tensor(x);mask=tensor(m); t=t*(1-mask)+mask
        p=model(t[None].to(DEVICE),mask[None].to(DEVICE))[0].float().cpu().permute(1,2,0).numpy(); return p[...,0] if p.shape[-1]==1 else gray_of(p)
    return predict

def lama(out):
    path=out/'checkpoints'/'big-lama.pt';path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix('.download');torch.hub.download_url_to_file(LAMA_URL,str(tmp));tmp.rename(path)
    (out/'lama_sha256.txt').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n'+LAMA_URL+'\n')
    return torch.jit.load(str(path),map_location=DEVICE).eval()

@torch.inference_mode()
def evaluate(df,predict,name,mode,seed,mask_seed,out,scorer,limit=0):
    test=df[df.split=='test'].sort_values('image_id');test=test.head(limit) if limit else test
    if test.empty:raise ValueError('No test images')
    # Warm up the complete prediction path; timings exclude scoring but include input conversion/transfer.
    g=gray(test.iloc[0].local_path); m=fracture('edge',BANDS[0],mask_seed)
    for _ in range(5):predict(g,m)
    rows=[]
    for row,key,kind,band,ms,m in case_grid(test,mask_seed):
        g=gray(row.local_path); sync();t=time.perf_counter();p=predict(g,m);sync();elapsed=time.perf_counter()-t
        if p.shape!=g.shape or not np.isfinite(p).all():raise ValueError(f'Invalid prediction {key}')
        scores,c=scorer(g,p,m);rows.append(dict(model=name,mode=mode,train_seed=seed,case_id=key,image_id=row.image_id,group_id=row.group_id,mask_type=kind,size_band=band,mask_seed=ms,seconds=elapsed,**shape_features(m),**scores))
    dest=out/f'eval_{name}_{mode}_{seed}.csv';tmp=dest.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(dest);print('Saved',dest,flush=True)

METRICS=['global_psnr','hole_psnr','global_ssim','hole_ssim','global_lpips','hole_lpips','hole_mae','seconds']
def bootstrap(x,rng,n=10000):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan,np.nan
    sims=np.concatenate([x[rng.integers(0,len(x),size=(min(500,n-i),len(x)))].mean(1) for i in range(0,n,500)])
    return float(x.mean()),float(np.quantile(sims,.025)),float(np.quantile(sims,.975))
def signflip(x,rng,n=10000):
    x=np.asarray(x,float); obs=abs(x.mean()); hits=0
    for i in range(0,n,500):
        z=rng.choice([-1,1],size=(min(500,n-i),len(x)));hits+=int((np.abs((z*x).mean(1))>=obs-1e-12).sum())
    return (hits+1)/(n+1)
def summarize(out):
    paths=sorted(out.glob('eval_*.csv'))
    if not paths:raise ValueError('No eval CSV files')
    df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True);df.to_csv(out/'all_cases.csv',index=False)
    # Average test masks/views within object, then training seeds; training-seed SD separate.
    rng=np.random.default_rng(986); rows=[]
    for strat in [[],['mask_type'],['size_band'],['mask_type','size_band']]:
        cols=['model','mode']+strat
        for key,g in df.groupby(cols):
            key=key if isinstance(key,tuple) else (key,); per=g.groupby('group_id')[METRICS].mean(); perseed=g.groupby(['train_seed','group_id'])[METRICS].mean().groupby('train_seed').mean()
            for met in METRICS:
                mean,lo,hi=bootstrap(per[met],rng);rows.append(dict(**dict(zip(cols,key)),stratum='+'.join(strat) or 'all',metric=met,mean=mean,ci_low=lo,ci_high=hi,n_visual_groups=len(per),n_cases=g.case_id.nunique(),n_train_seeds=g.train_seed.nunique(),seed_sd=perseed[met].std(ddof=1)))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    # All paired method/mode contrasts in hole PSNR; common cases only, report missing overlap.
    df['arm']=df.model+'|'+df['mode']; case=df.groupby(['arm','group_id','case_id']).hole_psnr.mean().reset_index();piv=case.pivot(index=['group_id','case_id'],columns='arm',values='hole_psnr'); pairs=[]
    for a,b in itertools.combinations(piv.columns,2):
        sub=piv[[a,b]].dropna(); delta=(sub[a]-sub[b]).groupby('group_id').mean();
        if len(delta)<2:continue
        mean,lo,hi=bootstrap(delta,rng);pairs.append(dict(a=a,b=b,mean_delta_db=mean,ci_low=lo,ci_high=hi,n_visual_groups=len(delta),n_paired_cases=len(sub),p=signflip(delta,rng)))
    if pairs:
        order=np.argsort([p['p'] for p in pairs]); prev=0
        for j,i in enumerate(order):prev=max(prev,min(1,(len(pairs)-j)*pairs[i]['p']));pairs[i]['p_holm']=prev
    pd.DataFrame(pairs).to_csv(out/'paired_hole_psnr.csv',index=False)

def real_eval(real_manifest,root,out,model):
    """Optional private qualitative output; no ground truth or fabricated expert scores."""
    df=pd.read_csv(real_manifest,dtype=str,keep_default_na=False); target=out/'PRIVATE_real_outputs';target.mkdir(exist_ok=True);rows=[];pred=predictor('lama',model)
    for row in df.itertuples(index=False):
        g=gray(Path(root)/row.image_path)
        with Image.open(Path(root)/row.mask_path) as im:m=(np.asarray(im.convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>127).astype(np.uint8)
        if not 0<m.mean()<1:raise ValueError('Invalid real mask')
        with torch.inference_mode():p=pred(g,m)
        c=np.where(m,p,g); Image.fromarray(np.uint8(np.clip(c,0,1)*255)).save(target/f'{row.case_id}_generated.png');rows.append(dict(case_id=row.case_id,**shape_features(m)))
    pd.DataFrame(rows).to_csv(out/'real_mask_geometry.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest');p.add_argument('--root',default='.');p.add_argument('--out',required=True);p.add_argument('--assign-splits',action='store_true');p.add_argument('--audit-only',action='store_true');p.add_argument('--provisional-visual-groups',action='store_true');p.add_argument('--methods',default='telea,lama,rfa_lite,pconv_lite');p.add_argument('--modes',default='gray,rgb');p.add_argument('--seeds',default='42');p.add_argument('--mask-seed',type=int,default=986);p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch',type=int,default=4);p.add_argument('--limit',type=int,default=0);p.add_argument('--no-lpips',action='store_true');p.add_argument('--summary-only',action='store_true');p.add_argument('--real-manifest');p.add_argument('--demo',action='store_true');args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if args.summary_only:summarize(out);return
    if args.demo:
        # No archaeological claims: deterministic shape test and analytic metric verification.
        for k,b in itertools.product(TYPES,BANDS):
            for i in range(10):
                m=fracture(k,b,stable_seed(i,k,b));assert b[0]<=m.mean()<=b[1]
        m=fracture('edge',BANDS[0],12);g=np.zeros((SIZE,SIZE),np.float32);q=np.ones_like(g)*.5;s,_=Scorer(False)(g,q,m);assert abs(s['global_psnr']-s['hole_psnr']+10*np.log10(m.mean()))<1e-4
        for k in ['rfa_lite','pconv_lite','gated_lite','unet_lite']:
            for c in [1,3]:assert TinyUNet(c,k)(torch.rand(1,c,32,32),torch.zeros(1,1,32,32)).shape==(1,c,32,32)
        print('Synthetic smoke test passed (not archaeological results).');return
    if not args.manifest:raise ValueError('--manifest is required')
    df=load_manifest(args.manifest,args.root,not args.assign_splits)
    if args.assign_splits:df=assign_splits(df);df.drop(columns='local_path').to_csv(out/'manifest_grouped.csv',index=False)
    candidates=audit(df,out);print('Duplicate candidates:',candidates,'; visual grouping is a proxy, not verified object identity.')
    df.drop(columns=['local_path','image_path']).to_csv(out/'manifest_metadata_only.csv',index=False)
    if args.audit_only:return
    if not args.provisional_visual_groups:raise ValueError('Use --provisional-visual-groups only for a disclosed visual-cluster benchmark; this is not object-level validation.')
    # Explicit provisional grouping, not a claim of archaeological object identification.
    if args.limit and args.limit<1:raise ValueError('Invalid limit')
    meta=dict(args=vars(args),device=str(DEVICE),gpu=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU',torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),manifest_hash=manifest_hash(df),numpy=np.__version__,opencv=cv2.__version__)
    env_file=out/'environment.json'
    if env_file.exists():
        prior=json.loads(env_file.read_text()); pa=prior['args']
        if prior['manifest_hash']!=meta['manifest_hash'] or any(pa[k]!=vars(args)[k] for k in ['mask_seed','limit','no_lpips','epochs','batch']) or prior['gpu']!=meta['gpu'] or prior['torch']!=meta['torch']:raise ValueError('Use a new output folder for a different dataset, GPU, metric configuration or training schedule.')
    env_file.write_text(json.dumps(meta,indent=2,default=str)); scorer=Scorer(not args.no_lpips)
    for method in args.methods.split(','):
        if method in ['telea','lama']:
            if (out/f'eval_{method}_gray_{"pretrained" if method=="lama" else "none"}.csv').exists() and not (method=='lama' and args.real_manifest):continue
            model=lama(out) if method=='lama' else None;evaluate(df,predictor(method,model),method,'gray','pretrained' if method=='lama' else 'none',args.mask_seed,out,scorer,args.limit)
            if method=='lama' and args.real_manifest:real_eval(args.real_manifest,args.root,out,model)
            del model
        elif method in ['rfa_lite','pconv_lite','gated_lite','unet_lite']:
            for mode,seed in itertools.product(args.modes.split(','),map(int,args.seeds.split(','))):
                if (out/f'eval_{method}_{mode}_{seed}.csv').exists():continue
                model=train(df,method,mode,seed,args.epochs,args.batch,out);evaluate(df,predictor(method,model,mode),method,mode,seed,args.mask_seed,out,scorer,args.limit);del model
                if DEVICE.type=='cuda':torch.cuda.empty_cache()
        else:raise ValueError(method)
    summarize(out)
if __name__=='__main__':main()
