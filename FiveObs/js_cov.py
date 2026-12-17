"""Jiangsu native-level NMC B and sample-variance R."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from datetime import datetime,timedelta

BFILE="nmc_four_category_B.npz"
RFILE="R_diagonal_native_wrf_level.npz"
labels=["LWC_QCLOUD","CLOUD_IWC_QICE","RWC_QRAIN","FWC_QFROZEN"]
def read_matrices(folder):
    with np.load(folder/BFILE,allow_pickle=False) as a:
        B=a["B_regularized"]
        z=a["height_agl_km"]
        names=a["state_names"].astype(str)
    n=len(z)
    if B.shape!=(4*n,4*n) or names.shape!=(4*n,) or not all(all(s.startswith(label+"_") for s in names[q*n:(q+1)*n]) for q,label in enumerate(labels)):
        raise ValueError(f"{folder/BFILE}: B 顺序应为云水、云冰、雨、雪霰合计，每类 {n} 层")
    if not np.isfinite(B).all() or not np.allclose(B,B.T,atol=1e-12):raise ValueError("B 非有限或不对称")
    np.linalg.cholesky(B)
    with np.load(folder/RFILE,allow_pickle=False) as a:
        R=a["R"]; h=a["height_agl_km"]; count=a["sample_count"]; bias=a["bias_dbz"]
    if R.shape!=(len(h),len(h)) or count.shape!=h.shape or bias.shape!=h.shape:raise ValueError("R 高度、样本数、偏差维度不一致")
    if not np.allclose(R[~np.eye(len(h),dtype=bool)],0):raise ValueError("当前江苏 R 要求对角阵")
    for grid in [z,h]:
        if not np.isfinite(grid).all() or np.any(np.diff(grid)<=0): raise ValueError("矩阵 AGL 高度须有限且递增，单位 km")
    ok=np.flatnonzero((count>=2)&np.isfinite(bias)&np.isfinite(R.diagonal())&(R.diagonal()>0))
    if not ok.size:raise ValueError("R 无有效层，至少两份样本且方差须为正")
    return B,z,R.diagonal(),h,count,bias,ok

def map_levels(df,folder,tolerance):
    B,z,var,h,count,bias,ok=read_matrices(folder)
    x=df.height_agl_km.to_numpy()
    ib=np.abs(x[:,None]-z).argmin(axis=1)
    ir=ok[np.abs(x[:,None]-h[ok]).argmin(axis=1)]
    df["B_level"]=ib;df["R_level"]=ir
    df["B_dz_m"]=abs(x-z[ib])*1000;df["R_dz_m"]=abs(x-h[ir])*1000
    df["R_n"]=count[ir];df["obs_std_dbz"]=np.sqrt(var[ir]);df["bias_dbz"]=bias[ir]
    df["target_dbz"]=df.observed_dbz-bias[ir]
    df["matched"]=(df.B_dz_m<=tolerance)&(df.R_dz_m<=tolerance)&(x>=0)&(x<=12)
    df["used_candidate"]=df.used_candidate & df.matched
    idx=np.flatnonzero(df.used_candidate)
    # If two WRF levels share one B level, use a single increment per species.
    nodes,inverse=np.unique(ib[idx],return_inverse=True)
    select=np.concatenate([nodes+j*len(z) for j in range(4)])
    return idx,inverse,B[np.ix_(select,select)],np.diag(var[ir[idx]]),select

