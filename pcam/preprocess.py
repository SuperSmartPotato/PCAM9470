import numpy as np
from scipy.signal import savgol_filter

def l2_rows(x):
    values=np.asarray(x,dtype=np.float64)
    return (values/(np.linalg.norm(values,axis=1,keepdims=True)+1e-8)).astype(np.float32)

def savgol_l2(x,window=9,poly=3):
    values=savgol_filter(np.asarray(x,dtype=np.float64),window_length=window,polyorder=poly,axis=1)
    values=np.clip(values,0,None)
    return l2_rows(values)

def with_diff1(x,window=9):
    values=np.asarray(x,dtype=np.float32)
    difference=np.diff(values,axis=1,prepend=values[:,:1])
    kernel=np.ones(window,dtype=np.float32)/window
    padding=window//2
    padded=np.pad(difference,((0,0),(padding,padding)),mode="edge")
    smoothed=np.stack([np.convolve(row,kernel,mode="valid") for row in padded],axis=0)
    smoothed=l2_rows(smoothed)
    return np.concatenate([values,smoothed],axis=1)

def classifier_features(x):
    return with_diff1(savgol_l2(x,window=9,poly=3),window=9)

def baseline_corrected(x):
    from pybaselines import Baseline
    values=savgol_filter(np.asarray(x,dtype=np.float64),window_length=11,polyorder=3,axis=1)
    corrected=[]
    algorithm=Baseline()
    for row in values:
        first,_=algorithm.arpls(row,lam=1e6)
        stage_one=row-first
        second,_=algorithm.asls(stage_one,lam=5e6,p=0.001)
        stage_two=stage_one-second
        final=savgol_filter(stage_two,window_length=9,polyorder=3)
        corrected.append(np.clip(final,0,None))
    return l2_rows(np.stack(corrected))


