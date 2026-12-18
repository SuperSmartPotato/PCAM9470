import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralPE(nn.Module):
    def __init__(self,d_model,max_len=512,dropout=0.1):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        pos=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div=torch.exp(torch.arange(0,d_model,2).float()*-(math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(pos*div)
        pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer("pe",pe.unsqueeze(0))
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        return self.drop(x+self.pe[:,:x.size(1)])

class CrossAttentionMixer(nn.Module):
    def __init__(self,d_model=96,nhead=4,n_layers=3,dropout=0.08,gain_amp=0.18,add_amp=0.04,patch=8):
        super().__init__()
        self.gain_amp=gain_amp
        self.add_amp=add_amp
        self.patch=patch
        self.embed_i=nn.Conv1d(1,d_model,kernel_size=patch,stride=patch)
        self.embed_j=nn.Conv1d(1,d_model,kernel_size=patch,stride=patch)
        self.pe=SpectralPE(d_model,max_len=2048//patch+8,dropout=dropout)
        layer_i=nn.TransformerDecoderLayer(d_model=d_model,nhead=nhead,dim_feedforward=d_model*4,dropout=dropout,batch_first=True,activation="gelu",norm_first=True)
        layer_j=nn.TransformerDecoderLayer(d_model=d_model,nhead=nhead,dim_feedforward=d_model*4,dropout=dropout,batch_first=True,activation="gelu",norm_first=True)
        self.cross_ij=nn.TransformerDecoder(layer_i,num_layers=n_layers)
        self.cross_ji=nn.TransformerDecoder(layer_j,num_layers=n_layers)
        self.film=nn.Sequential(nn.Linear(1,d_model*2),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(d_model*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.norm=nn.LayerNorm(d_model)
        self.up=nn.Sequential(nn.ConvTranspose1d(d_model,64,4,2,1),nn.GELU(),nn.ConvTranspose1d(64,32,4,2,1),nn.GELU(),nn.ConvTranspose1d(32,16,4,2,1),nn.GELU())
        self.head_gain=nn.Conv1d(16,1,5,padding=2)
        self.head_add=nn.Conv1d(16,1,5,padding=2)
        self.smooth=31
    def tokens(self,e,embed):
        return self.pe(embed(e.unsqueeze(1)).transpose(1,2))
    def forward(self,e_i,e_j,x_phys,a_i,return_aux=False):
        if a_i.dim()==1:
            a_i=a_i.unsqueeze(1)
        ti=self.tokens(e_i,self.embed_i)
        tj=self.tokens(e_j,self.embed_j)
        hi=self.cross_ij(ti,tj)
        hj=self.cross_ji(tj,ti)
        h=self.fuse(torch.cat([hi,hj],dim=-1))
        gamma,beta=self.film(a_i).chunk(2,dim=-1)
        h=self.norm(h*(1+gamma.unsqueeze(1))+beta.unsqueeze(1))
        feat=self.up(h.transpose(1,2))
        if feat.size(-1)!=x_phys.size(-1):
            feat=F.interpolate(feat,size=x_phys.size(-1),mode="linear",align_corners=False)
        gain_raw=self.head_gain(feat)
        add_raw=self.head_add(feat)
        gain_raw=F.avg_pool1d(gain_raw,self.smooth,1,self.smooth//2)
        add_raw=F.avg_pool1d(add_raw,self.smooth,1,self.smooth//2)
        gain=1.0+self.gain_amp*torch.tanh(gain_raw.squeeze(1))
        add=self.add_amp*torch.tanh(add_raw.squeeze(1))
        y=torch.clamp(x_phys*gain+add,min=0.0)
        y=y/(y.norm(dim=-1,keepdim=True)+1e-8)
        if return_aux:
            return y,{"gain":gain,"add":add}
        return y

def cosine_loss(pred,target):
    pred=pred/(pred.norm(dim=-1,keepdim=True)+1e-8)
    target=target/(target.norm(dim=-1,keepdim=True)+1e-8)
    return (1.0-(pred*target).sum(-1)).mean()
