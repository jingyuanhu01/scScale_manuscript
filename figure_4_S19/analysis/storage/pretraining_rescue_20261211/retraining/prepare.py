from pathlib import Path
import os,json,hashlib
import anndata as ad
import numpy as np
from scipy import sparse
R=Path("@ROOT@/storage/pretraining_rescue_20261211/retraining").parent
D=R/"retraining"; outdir=D/"inputs";outdir.mkdir(exist_ok=True)
seed=int(os.environ["SLURM_ARRAY_TASK_ID"])
source=R/f"data/compact_12800k/sctab_seed{seed}_n12800000_panel.h5ad"
a=ad.read_h5ad(source,backed="r")
assert a.shape==(12800000,2000)
records=[]
for n in [2048,1600000,3200000]:
 out=outdir/f"sctab_seed{seed}_n{n}_panel.h5ad"
 if (out.with_suffix(".json")).exists():
  records.append(json.loads(out.with_suffix(".json").read_text()));continue
 print("PREPARING",seed,n,flush=True)
 b=a[:n].to_memory()
 assert b.obs_names.equals(a.obs_names[:n])
 assert "retained_total_umi" in b.obs
 tmp=out.with_suffix(".tmp.h5ad");b.write_h5ad(tmp,compression="gzip");del b
 check=ad.read_h5ad(tmp,backed="r")
 assert check.shape==(n,2000) and check.obs_names.equals(a.obs_names[:n]) and check.var_names.equals(a.var_names)
 for start in range(0,n,50000):
  end=min(n,start+50000)
  assert (sparse.csr_matrix(check.X[start:end])!=sparse.csr_matrix(a.X[start:end])).nnz==0
 assert np.array_equal(check.obs.retained_total_umi.to_numpy(),a.obs.retained_total_umi.iloc[:n].to_numpy())
 check.file.close();os.replace(tmp,out)
 h=hashlib.sha256()
 with out.open("rb") as f:
  for x in iter(lambda:f.read(8*1024*1024),b""):h.update(x)
 rec={"seed":seed,"cells":n,"shape":[n,2000],"source":str(source),"path":str(out),"sha256":h.hexdigest(),"all_panel_counts_equal":True,"all_total_umi_equal":True,"all_cell_ids_equal":True}
 out.with_suffix(".json").write_text(json.dumps(rec,indent=2)+"\n");records.append(rec)
 print("READY",json.dumps(rec),flush=True)
a.file.close()
(D/f"INPUT_READY_seed{seed}.json").write_text(json.dumps(records,indent=2)+"\n")
