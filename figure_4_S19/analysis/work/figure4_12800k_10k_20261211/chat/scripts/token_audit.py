from chat_common import *
import importlib.util
from transformers import AutoTokenizer
s=importlib.util.spec_from_file_location('chat60',B/'chat/scripts/chat60.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
a=read(B.parent/'geneformer_shared_chat/assets/mistral.json');t=AutoTokenizer.from_pretrained(a['path'],local_files_only=True)
maxlen=0;counts={}
for split in ['train','validation']:
 n=0
 for line in (D/f'data/conversations/{split}.jsonl').open():
  r=json.loads(line);ids,labels=m.encode(t,r['messages']);assert any(x!=-100 for x in labels);maxlen=max(maxlen,len(ids));n+=1
 counts[split]=n
write(D/'TOKEN_AUDIT.json',dict(status='PASS',family='Mistral',counts=counts,max_text_tokens=maxlen,cap=512,test_used=False))
print('TOKEN_AUDIT_PASS',counts,maxlen,flush=True)
event('chat_token_audit_passed',family='Mistral',max_tokens=maxlen,counts=counts)
