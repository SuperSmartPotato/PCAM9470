from copy import deepcopy
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from .config import LETTERS,PAIR_CODES
from .model import CrossAttentionMixer,cosine_loss
from .physics import mix_slmm_pair

def fit_scales(x,e_i,e_j,grid=17):
    x=x.astype(np.float64)/(np.linalg.norm(x)+1e-8)
    best=(-1.0,1.0,1.0,0.5)
    scales=np.linspace(0.25,1.8,grid)
    for a_i in np.linspace(0.12,0.88,17):
        for s_i in scales:
            term=a_i*s_i*e_i
            for s_j in scales:
                mix=np.clip(term+(1-a_i)*s_j*e_j,0,None)
                score=float(np.dot(x,mix/(np.linalg.norm(mix)+1e-8)))
                if score>best[0]:
                    best=(score,float(s_i),float(s_j),float(a_i))
    return best[1],best[2],best[3],best[0]

def normalized(x):
    x=np.clip(x,0,None)
    return (x/(np.linalg.norm(x)+1e-8)).astype(np.float32)

def build_reference_pairs(x_pure,y_pure,x_reference,y_reference,n_aug=180,seed=100):
    rng=np.random.default_rng(seed)
    grouped={c:x_pure[y_pure==c] for c in range(5)}
    e_i_all=[];e_j_all=[];phys_all=[];target_all=[];abundance_all=[]
    for x_real,label in zip(x_reference,y_reference):
        code=PAIR_CODES[int(label)]
        i=LETTERS.index(code[0]);j=LETTERS.index(code[1])
        x_real=x_real.astype(np.float64)/(np.linalg.norm(x_real)+1e-8)
        for k in range(n_aug):
            e_i=grouped[i][rng.integers(0,len(grouped[i]))]
            e_j=grouped[j][rng.integers(0,len(grouped[j]))]
            s_i,s_j,a_i,_=fit_scales(x_real,e_i,e_j)
            s_i=float(np.clip(s_i*rng.uniform(0.88,1.12),0.2,2.0))
            s_j=float(np.clip(s_j*rng.uniform(0.88,1.12),0.2,2.0))
            a_i=float(np.clip(a_i+rng.normal(0,0.03),0.08,0.92))
            x_phys=mix_slmm_pair(e_i,e_j,a_i,s_i,s_j,rng)
            if k%5==0:
                target=normalized(x_real)
            else:
                tau=float(rng.uniform(0.40,0.85))
                target=normalized((1.0-tau)*x_phys+tau*x_real)
            e_i_all.append(e_i.astype(np.float32));e_j_all.append(e_j.astype(np.float32));phys_all.append(x_phys);target_all.append(target);abundance_all.append(a_i)
    return np.stack(e_i_all),np.stack(e_j_all),np.stack(phys_all),np.stack(target_all),np.asarray(abundance_all,dtype=np.float32)[:,None]

class ModelEMA:
    def __init__(self,model,decay=0.996):
        self.ema=deepcopy(model).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.decay=decay
    @torch.no_grad()
    def update(self,model):
        for ema_parameter,parameter in zip(self.ema.parameters(),model.parameters()):
            ema_parameter.data.mul_(self.decay).add_(parameter.data,alpha=1.0-self.decay)
        for ema_buffer,buffer in zip(self.ema.buffers(),model.buffers()):
            ema_buffer.data.copy_(buffer.data)

def train_generator(x_pure,y_pure,x_reference,y_reference,seed=100,n_aug=180,epochs=80,batch_size=64,learning_rate=1e-3):
    torch.manual_seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays=build_reference_pairs(x_pure,y_pure,x_reference,y_reference,n_aug=n_aug,seed=seed)
    dataset=TensorDataset(*[torch.from_numpy(array) for array in arrays])
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,drop_last=True)
    model=CrossAttentionMixer().to(device)
    ema=ModelEMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=2e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    for epoch in range(1,epochs+1):
        model.train()
        w_target=0.40+0.40*(epoch/epochs)
        w_phys=0.50-0.25*(epoch/epochs)
        for e_i,e_j,x_phys,x_target,a_i in loader:
            e_i=e_i.to(device);e_j=e_j.to(device);x_phys=x_phys.to(device);x_target=x_target.to(device);a_i=a_i.to(device)
            pred,aux=model(e_i,e_j,x_phys,a_i,return_aux=True)
            loss=w_target*cosine_loss(pred,x_target)+0.20*torch.mean(torch.abs(pred-x_target))+w_phys*cosine_loss(pred,x_phys)+0.10*torch.mean(torch.abs(pred-x_phys))+0.05*torch.mean(torch.abs(aux["gain"]-1.0))+0.05*torch.mean(torch.abs(aux["add"]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step();ema.update(model)
        scheduler.step()
    return ema.ema.eval()

@torch.no_grad()
def synthesize_blended(model,x_pure,y_pure,n_per_pair=1200,seed=100,blend=0.05,batch_size=256):
    device=next(model.parameters()).device
    model.eval()
    rng=np.random.default_rng(seed)
    grouped={c:x_pure[y_pure==c] for c in range(5)}
    spectra=[];labels=[]
    for code in PAIR_CODES:
        i=LETTERS.index(code[0]);j=LETTERS.index(code[1]);pair_id=PAIR_CODES.index(code)
        e_i_batch=[];e_j_batch=[];phys_batch=[];abundance_batch=[]
        for _ in range(n_per_pair):
            e_i=grouped[i][rng.integers(0,len(grouped[i]))]
            e_j=grouped[j][rng.integers(0,len(grouped[j]))]
            a_i=float(rng.uniform(0.09,0.91))
            x_phys=mix_slmm_pair(e_i,e_j,a_i,float(rng.uniform(0.3,1.5)),float(rng.uniform(0.3,1.5)),rng)
            e_i_batch.append(e_i.astype(np.float32));e_j_batch.append(e_j.astype(np.float32));phys_batch.append(x_phys);abundance_batch.append(a_i)
        e_i_batch=np.stack(e_i_batch);e_j_batch=np.stack(e_j_batch);phys_batch=np.stack(phys_batch);abundance_batch=np.asarray(abundance_batch,dtype=np.float32)[:,None]
        output=[]
        for start in range(0,n_per_pair,batch_size):
            part=slice(start,start+batch_size)
            x_phys=torch.from_numpy(phys_batch[part]).to(device)
            corrected=model(torch.from_numpy(e_i_batch[part]).to(device),torch.from_numpy(e_j_batch[part]).to(device),x_phys,torch.from_numpy(abundance_batch[part]).to(device))
            mixed=(1.0-blend)*x_phys+blend*corrected
            mixed=torch.clamp(mixed,min=0.0)
            mixed=mixed/(mixed.norm(dim=-1,keepdim=True)+1e-8)
            output.append(mixed.cpu().numpy().astype(np.float32))
        spectra.append(np.concatenate(output));labels.append(np.full(n_per_pair,pair_id,dtype=np.int32))
    return np.concatenate(spectra),np.concatenate(labels)
