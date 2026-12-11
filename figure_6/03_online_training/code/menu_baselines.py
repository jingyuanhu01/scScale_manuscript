"""Explicit batch-menu TypiClust and online regression-kernel BADGE adaptations.

Selectors receive features and observed identities, never candidate responses or holdout.
"""
import warnings
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.linalg import cholesky, solve_triangular

def posterior_features(features, observed, sigma=0.1):
    features=np.asarray(features,dtype=np.float64)
    observed=np.asarray(observed,dtype=np.float64)
    gram=np.eye(features.shape[1])+observed.T@observed/(sigma*sigma)
    lower=cholesky(gram,lower=True)
    result=solve_triangular(lower,features.T,lower=True).T
    assert np.isfinite(result).all()
    return result

def d2_weights(pool, centers):
    if len(centers)==0:
        return np.ones(len(pool),dtype=float)
    return np.maximum(cdist(pool,centers,metric='sqeuclidean').min(axis=1),0.)

def badge_pick(pool, centers, rng):
    # Continue k-means++ seeding across acquisition rounds. The initial center
    # is uniform, as in the regression BMDAL/ITERPERT implementation.
    weights=d2_weights(pool,centers)
    if not np.isfinite(weights).all():raise ValueError('Nonfinite D2 distances')
    p=weights/weights.sum() if weights.sum()>1e-20 else None
    i=int(rng.choice(len(pool),p=p))
    return i,float(weights[i])

def typical_from_labels(pool, observed, labels, k=20):
    n=len(pool);pl=labels[:n];ol=labels[n:]
    clusters=np.unique(pl)
    order=sorted(clusters,key=lambda c:(int(np.sum(ol==c)),-int(np.sum(labels==c)),int(c)))
    c=order[0];ix=np.flatnonzero(pl==c)
    if len(ix)==1:return int(ix[0]),1.0
    distances=cdist(pool[ix],pool[ix])
    np.fill_diagonal(distances,np.inf)
    neighbors=min(k,max(1,len(ix)//2))
    means=np.partition(distances,neighbors-1,axis=1)[:,:neighbors].mean(axis=1)
    typicality=1/(means+1e-5)
    i=int(np.argmax(typicality))
    return int(ix[i]),float(typicality[i])

def typiclust_pick(pool, observed, seed):
    x=np.concatenate([pool,observed],axis=0).astype(np.float64)
    k=min(len(observed)+1,len(x),len(np.unique(x,axis=0)))
    if k==1:labels=np.zeros(len(x),dtype=int)
    else:
        best=None
        for repeat in range(3):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='One of the clusters is empty')
                centers,lab=kmeans2(x,k,iter=30,minit='++',seed=np.random.RandomState(seed+repeat),check_finite=True)
            value=float(np.sum((x-centers[lab])**2))
            if best is None or value<best[0]:best=(value,lab)
        labels=best[1]
    return typical_from_labels(pool,observed,labels)
