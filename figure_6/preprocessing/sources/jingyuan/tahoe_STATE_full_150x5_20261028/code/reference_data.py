"""Real cached pilot data, explicit admitted states, exact epochs and paired replay."""
import json
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from training_common import DATA_ROOT,seed


@dataclass
class CellSet:
    target: np.ndarray
    control: np.ndarray
    latest: bool=False


class PilotData:
    def __init__(self):
        self.meta=pd.read_parquet(DATA_ROOT/'plan/PILOT_UIDS.parquet').sort_values('row').reset_index(drop=True)
        assert np.array_equal(self.meta.row,np.arange(len(self.meta)))
        self.z=np.load(DATA_ROOT/'data/PILOT_SE.npy',mmap_mode='r')
        self.y=np.load(DATA_ROOT/'data/PILOT_GENE_TARGETS.npy',mmap_mode='r')
        assert self.z.shape==(2005739,2048) and self.y.shape==(2005739,1977)
        self.gid=self.meta.group_id.to_numpy(np.int32)
        self.control_mask=self.meta.role.eq('control').to_numpy()
        self.validation_mask=self.meta.calibration_validation.to_numpy(bool)
        self.controls={line:c.row.to_numpy(np.int64) for line,c in self.meta[self.control_mask].groupby('cell_name')}
        assert len(self.controls)==10 and all(len(v)==750 for v in self.controls.values())
        names=json.loads((DATA_ROOT/'data/DRUG_NAMES.json').read_text())
        self.drugs=np.load(DATA_ROOT/'data/DRUG_VECTORS.npy')
        self.drug_index={name:i for i,name in enumerate(names)}
        self.groups={int(g):c.row.to_numpy(np.int64) for g,c in self.meta[~self.control_mask].groupby('group_id')}
        self.group_info={int(g):(c.iloc[0].cell_name,c.iloc[0].drug) for g,c in self.meta[~self.control_mask].groupby('group_id')}
        self.calibration=json.loads((DATA_ROOT/'plan/CALIBRATION_UID_ORDER.json').read_text())
        self.calibration={x['group_id']:x for x in self.calibration}
        self.internal_validation={g:np.asarray(x['validation_rows'],np.int64) for g,x in self.calibration.items()}
        self.internal_training={g:np.asarray(x['training_rows'],np.int64) for g,x in self.calibration.items()}
        assert sum(map(len,self.groups.values()))==1998239
        assert sum(map(len,self.internal_validation.values()))==110080

    def cell_set(self,rows,rng,latest=False):
        rows=np.asarray(rows,dtype=np.int64)
        assert len(rows)>0 and not self.control_mask[rows].any()
        g=int(self.gid[rows[0]])
        assert (self.gid[rows]==g).all()
        line,_=self.group_info[g]
        return CellSet(rows,rng.choice(self.controls[line],len(rows),replace=True),latest)

    def arrays(self,sets):
        for cells in sets:
            g=int(self.gid[cells.target[0]])
            line,drug=self.group_info[g]
            assert np.isin(cells.control,self.controls[line]).all()
            yield np.asarray(self.z[cells.control]),self.drugs[self.drug_index[drug]],np.asarray(self.z[cells.target]),np.asarray(self.y[cells.target])

    def full_pilot(self):
        return State(self,self.groups)

    def calibration_state(self,description):
        groups={g:self.internal_training[g][:n] for g,n in zip(description['pilot_group_ids'],description['counts']) if n>0}
        assert sum(map(len,groups.values()))==description['N']
        return State(self,groups,forbid_validation=True)


class State:
    def __init__(self,data,groups,forbid_validation=False):
        self.data=data
        self.groups={int(g):np.asarray(rows,np.int64) for g,rows in groups.items() if len(rows)}
        assert self.groups
        for g,rows in self.groups.items():
            assert len(np.unique(rows))==len(rows) and (data.gid[rows]==g).all()
            assert not data.control_mask[rows].any()
            if forbid_validation:assert not data.validation_mask[rows].any()
        self.N=sum(map(len,self.groups.values()))
        self.ids=np.array(sorted(self.groups),np.int64)
        self.prob=np.array([len(self.groups[g]) for g in self.ids],float);self.prob/=self.prob.sum()
        self.forbid_validation=forbid_validation

    def fingerprint(self):
        digest=hashlib.sha256()
        for g in self.ids:
            digest.update(np.asarray([g],dtype=np.int64).tobytes())
            digest.update(self.groups[int(g)].tobytes())
        return digest.hexdigest()

    def epoch(self,random_seed,epoch):
        rng=np.random.default_rng(seed('V27_EXACT_EPOCH',random_seed,epoch))
        order=rng.permutation(len(self.ids))
        stream=np.concatenate([rng.permutation(self.groups[int(self.ids[i])]) for i in order])
        assert len(stream)==self.N
        for start in range(0,len(stream),1024):
            rows=stream[start:start+1024];labels=self.data.gid[rows]
            unique,first=np.unique(labels,return_index=True)
            result=[]
            for g in unique[np.argsort(first)]:
                group=rows[labels==g]
                result.extend(group[j:j+128] for j in range(0,len(group),128))
            assert sum(map(len,result))==len(rows)
            yield result

    def sets_for_epoch(self,rows,rng):
        return [self.data.cell_set(group,rng) for group in rows]

    def replay(self,rng,nsets):
        return [self.data.cell_set(rng.choice(self.groups[int(g)],128,replace=True),rng)
                for g in rng.choice(self.ids,nsets,p=self.prob)]

    def paired_replay(self,latest,rng):
        latest=np.asarray(latest,np.int64)
        assert len(latest)==1000 and len(np.unique(latest))==1000
        assert np.unique(self.data.gid[latest]).size==1
        if self.forbid_validation:assert not self.data.validation_mask[latest].any()
        g=int(self.data.gid[latest[0]])
        assert not np.isin(latest,self.groups.get(g,np.empty(0,np.int64))).any()
        shared=self.replay(rng,6)
        control=self.replay(rng,2)+shared
        action=[self.data.cell_set(rng.choice(latest,128,replace=True),rng,latest=True) for _ in range(2)]+shared
        assert sum(len(x.target) for x in action)==1024
        assert sum(len(x.target) for x in action if x.latest)==256
        for a,b in zip(control[2:],action[2:]):
            assert np.array_equal(a.target,b.target) and np.array_equal(a.control,b.control)
        return control,action

    def acquire(self,latest):
        latest=np.asarray(latest,np.int64)
        assert len(latest)==1000 and len(np.unique(latest))==1000
        g=int(self.data.gid[latest[0]]);assert (self.data.gid[latest]==g).all()
        assert not np.isin(latest,self.groups.get(g,np.empty(0,np.int64))).any()
        groups=dict(self.groups);groups[g]=np.concatenate([groups.get(g,np.empty(0,np.int64)),latest])
        return State(self.data,groups,self.forbid_validation)
