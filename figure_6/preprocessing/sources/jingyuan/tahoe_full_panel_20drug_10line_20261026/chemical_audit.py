from pathlib import Path
import sys,json
import pandas as pd
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'bank/pythonlibs'))
from rdkit import Chem,rdBase
G=pd.read_csv(W/'groups.csv');meta=pd.read_csv(W/'drugs.csv').set_index('drug')
meta.index=meta.index.astype(str).str.strip().str.casefold();assert meta.index.is_unique
drugs=sorted(G.loc[G.kind=='treated','drug'].unique());bad=[]
assert len({d.strip().casefold() for d in drugs})==len(drugs),'Drug aliases require canonical manifest rebuild'
supplements={k.strip().casefold():v for k,v in json.loads((W/'chemical_supplement.json').read_text()).items()}
for d in drugs:
 smiles=meta.loc[d.strip().casefold(),'canonical_smiles']
 if pd.notna(smiles):components=[dict(smiles=str(smiles))]
 else:components=supplements[d.strip().casefold()]['components']
 if any(Chem.MolFromSmiles(c['smiles']) is None for c in components):bad.append(d)
(W/'CHEMICAL_AUDIT.json').write_text(json.dumps(dict(drugs=len(drugs),invalid=bad,rdkit=rdBase.rdkitVersion),indent=2))
assert not bad,bad
print('All chemical structures valid:',len(drugs),flush=True)
