import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from chat_common import *
import importlib.util
from transformers import AutoTokenizer
S=B/'chat/modern'
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert read(D/'PREPARED.json')['status']=='PASS'
for family in ['qwen','gpt-oss','phi','llama']:
 r=read(S/f'{family}-scvi.json');assets=Path(r['asset_dir']);a=read(assets/'COMPLETE.json');assert a['status']=='PASS' and a['revision']==r['identity']['revision']
 for f,h in a['files'].items():assert sha(assets/f)==h,(family,f)
 print('WEIGHTS_VERIFIED',family,flush=True)
 backend=module('native_'+family,S/('backend4.py' if family=='llama' else 'backend_v2.py' if family=='phi' else 'backend_v1.py'))
 native=backend.native if family=='llama' else backend
 tokenizer=AutoTokenizer.from_pretrained(str(assets),local_files_only=True);maxlen=0;counts={}
 for split in ['train','validation']:
  n=0
  for line in (D/f'data/conversations/{split}.jsonl').open():
   row=json.loads(line);ids,labels=native.encode_conversation(tokenizer,row['messages'],native.template_kwargs(r));assert len(ids)<=512 and any(v!=-100 for v in labels);maxlen=max(maxlen,len(ids));n+=1
  counts[split]=n
 for enc in ['scvi','scgpt']:
  cfg=read(S/f'{family}-{enc}.json');out=D/f'runs/{family}-{enc}';identity=out/'run_identity.json'
  if identity.exists():assert read(identity)==cfg
  else:write(identity,cfg)
  root=B/'encoders'/enc
  for name,src in {'data/conversations':D/'data/conversations','outputs/aligned':root/'outputs/aligned','outputs/features_complete.json':root/'outputs/features_complete.json'}.items():link(out/name,src)
 write(D/f'{family}_READY.json',dict(status='PASS',asset_receipt_sha256=sha(assets/'COMPLETE.json'),max_text_tokens=maxlen,counts=counts,test_used=False))
 event('chat_family_cpu_preflight_passed',family=family,max_text_tokens=maxlen)
 print('FAMILY_READY',family,flush=True)
write(D/'MODERN_PREPARED.json',dict(status='PASS',families=['qwen','gpt-oss','phi','llama']))
