from pathlib import Path
import sys,math,json,time
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from numba import njit
@njit(cache=True)
def tie_sum(c):
 out=np.zeros(c.shape[1])
 for g in range(c.shape[1]):
  j=0
  while j<len(c):
   k=j+1
   while k<len(c) and c[k,g]==c[j,g]:k+=1
   n=k-j;out[g]+=n*n*n-n;j=k
 return out
@njit(cache=True)
def mw_p(x,c,cties):
 nx=x.shape[0];nc=c.shape[0];N=nx+nc;p=np.empty(x.shape[1])
 for g in range(x.shape[1]):
  a=np.sort(x[:,g]);u=0.;ties=cties[g];j=0
  while j<nx:
   k=j+1
   while k<nx and a[k]==a[j]:k+=1
   lo=np.searchsorted(c[:,g],a[j],side='left');hi=np.searchsorted(c[:,g],a[j],side='right');q=k-j;t=hi-lo;u+=q*(lo+.5*t);ties+=(t+q)**3-(t+q)-(t**3-t);j=k
  var=nx*nc/12.*((N+1)-ties/(N*(N-1)))
  p[g]=min(1.,math.erfc((abs(u-nx*nc/2.)-.5)/math.sqrt(2*var))) if var>0 else 1.
 return p
def bh(p):
 ix=np.argsort(p);q=np.empty_like(p);q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q
def lfc(mean,control):return np.log2((np.expm1(mean)+1e-9)/(np.expm1(control)+1e-9))
def selftest():
 from scipy.stats import mannwhitneyu
 rng=np.random.default_rng(42);errs=[]
 for discrete in [False,True]:
  c=rng.normal(size=(750,20)) if not discrete else rng.integers(0,5,size=(750,20)).astype(float);x=rng.normal(size=(128,20)) if not discrete else rng.integers(0,5,size=(128,20)).astype(float);c[:,0]=0;x[:,0]=0;cs=np.sort(c,axis=0);a=mw_p(x,cs,tie_sum(cs));b=mannwhitneyu(x,c,axis=0,method='asymptotic',use_continuity=True).pvalue;assert a[0]==1.;b=np.nan_to_num(b,nan=1.);errs.append(float(np.max(abs(a-b))));assert np.allclose(a,b,atol=1e-12)
 return errs