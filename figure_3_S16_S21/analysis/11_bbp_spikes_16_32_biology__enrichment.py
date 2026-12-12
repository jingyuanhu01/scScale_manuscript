"""Signed loading-tail enrichment with panel and detection-matched backgrounds."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

def bh(p):
    p=np.asarray(p,float); order=np.argsort(p); adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return adjusted

def read_sets(hallmark,reactome):
    sets=[]
    for collection,path in [('Hallmark',hallmark),('Reactome',reactome)]:
        for line in path.read_text().splitlines():
            x=line.split('\t')
            if len(x)<3:continue
            sets.append(dict(collection=collection,pathway=x[0],pathway_id=x[1] if collection=='Reactome' else x[0],genes=set(x[2:])))
    return sets

@lru_cache(maxsize=None)
def hg(N,K,n):
    result=hypergeom.pmf(np.arange(min(n,K)+1),N,K,n)
    assert abs(result.sum()-1)<1e-8
    return result

def conditional_p(hit,Ns,Ks,ns):
    if hit==0:return 1.
    distribution=np.array([1.])
    for N,K,n in zip(Ns,Ks,ns):
        if K and n:distribution=np.convolve(distribution,hg(int(N),int(K),int(n)))
    return float(np.clip(distribution[hit:].sum(),0,1))

def run(loadings,genes,detection,ranks,sets,out):
    assert len(genes)==len(set(genes))==2000
    lookup={g:i for i,g in enumerate(genes)}
    # qcut preserves ties rather than arbitrarily assigning tied detection rates.
    bins=np.asarray(pd.qcut(detection,10,labels=False,duplicates='drop'),int)
    nb=int(bins.max()+1); Ns=np.bincount(bins,minlength=nb)
    pd.DataFrame({'gene':genes,'detection_fraction':detection,'detection_stratum':bins+1}).to_csv(out/'gene_enrichment_background.csv',index=False)
    eligible=[]
    coverage=[]
    for s in sets:
        idx=np.array([lookup[g] for g in s['genes'] if g in lookup],int)
        coverage.append(dict(collection=s['collection'],pathway=s['pathway'],pathway_id=s['pathway_id'],n_total_genes=len(s['genes']),n_hvg_genes=len(idx),eligible=5<=len(idx)<=500))
        if 5<=len(idx)<=500:
            mask=np.zeros(len(genes),bool); mask[idx]=True
            eligible.append((s,mask,np.bincount(bins[idx],minlength=nb)))
    pd.DataFrame(coverage).to_csv(out/'pathway_coverage.csv',index=False)
    rows=[]; top=[]
    for j,rank in enumerate(ranks):
        for direction in ['positive','negative']:
            order=np.argsort(-loadings[:,j] if direction=='positive' else loadings[:,j])
            assert np.all(loadings[order[:100],j]>0) if direction=='positive' else np.all(loadings[order[:100],j]<0)
            for position,index in enumerate(order[:100],1):
                top.append(dict(rank=int(rank),direction=direction,position=position,gene=genes[index],loading=float(loadings[index,j]),squared_loading=float(loadings[index,j]**2),detection_fraction=float(detection[index])))
            for number in [25,50,100]:
                indices=order[:number]; ns=np.bincount(bins[indices],minlength=nb)
                for s,mask,Ks in eligible:
                    hits=int(mask[indices].sum()); K=int(mask.sum())
                    # Primary top-50 analysis gets both nulls; list-size sensitivity uses standard ORA.
                    conditional=conditional_p(hits,Ns,Ks,ns) if number==50 else np.nan
                    rows.append(dict(rank=int(rank),direction=direction,top_n=number,collection=s['collection'],pathway=s['pathway'],pathway_id=s['pathway_id'],
                        background_n=len(genes),pathway_in_background=K,overlap=hits,fold_enrichment=hits/(number*K/len(genes)),
                        p_hypergeom=float(hypergeom.sf(hits-1,len(genes),K,number)),p_detection_matched=conditional,
                        pathway_loading_mass=float(np.sum(loadings[mask,j]**2)),overlap_genes=';'.join(genes[k] for k in indices if mask[k])))
    frame=pd.DataFrame(rows)
    frame['q_hypergeom_global']=np.nan; frame['q_detection_matched_global']=np.nan
    for number,group in frame.groupby('top_n'):
        frame.loc[group.index,'q_hypergeom_global']=bh(group.p_hypergeom)
        if number==50:frame.loc[group.index,'q_detection_matched_global']=bh(group.p_detection_matched)
    frame['supported_both_nulls']=frame.top_n.eq(50)&frame.q_hypergeom_global.le(.05)&frame.q_detection_matched_global.le(.05)&frame.overlap.ge(3)
    frame.to_csv(out/'pathway_enrichment_all.csv.gz',index=False)
    frame.loc[frame.top_n.eq(50)].to_csv(out/'pathway_enrichment_top50.csv',index=False)
    frame.loc[frame.supported_both_nulls].sort_values('q_detection_matched_global').to_csv(out/'supported_pathway_hits.csv',index=False)
    pd.DataFrame(top).to_csv(out/'top_gene_loadings.csv',index=False)
    print('ENRICHMENT',len(eligible),'eligible pathways;',int(frame.supported_both_nulls.sum()),'primary hits supported under both backgrounds',flush=True)
    print(frame.loc[frame.supported_both_nulls,['rank','direction','collection','pathway','overlap','q_hypergeom_global','q_detection_matched_global','overlap_genes']].head(35).to_string(index=False),flush=True)
    return frame
