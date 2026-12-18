import numpy as np
from .config import L,NOISE_STD,SPECTRAL_GAIN_SMOOTH,SPECTRAL_GAIN_STD

def smooth(x,window):
    window=int(window)|1
    kernel=np.ones(window)/window
    pad=window//2
    return np.convolve(np.pad(x,(pad,pad),mode="edge"),kernel,mode="valid")

def spectral_gain(rng,std=SPECTRAL_GAIN_STD):
    gain=1.0+rng.normal(0.0,std,size=L)
    gain=smooth(gain,SPECTRAL_GAIN_SMOOTH)
    return gain/(gain.mean()+1e-8)

def l2(x):
    return (x/(np.linalg.norm(x)+1e-8)).astype(np.float32)

def mix_slmm_pair(e_i,e_j,a_i,s_i,s_j,rng,use_spectral_gain=True,use_additive_noise=True,noise_std=NOISE_STD):
    e_i=e_i.astype(np.float64)
    e_j=e_j.astype(np.float64)
    if use_spectral_gain:
        term_i=s_i*spectral_gain(rng)*e_i
        term_j=s_j*spectral_gain(rng)*e_j
    else:
        term_i=s_i*e_i
        term_j=s_j*e_j
    mixture=a_i*term_i+(1.0-a_i)*term_j
    if use_additive_noise:
        mixture=mixture+rng.normal(0.0,noise_std,size=L)
    return l2(np.clip(mixture,0.0,None))
