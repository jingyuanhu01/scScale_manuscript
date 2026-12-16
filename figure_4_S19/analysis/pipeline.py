"""Print a stage by default. --run executes only that stage in the active environment."""
import argparse, json, os, shlex, subprocess, sys
from pathlib import Path

root=Path(__file__).resolve().parent
f=root/'work/figure4_12800k_10k_20261211'
w=root/'storage'/f.name
pre=root/'work/pretraining_cell_scaling/scripts'
ext=pre/'cell_extension_12800k'
prep=f/'scripts'
chat=f/'chat'
inf=f/'inference3'
encoders=['scgpt','scvi','geneformer']
pairs=[m+'-'+e for e in encoders for m in ('mistral','qwen','gpt-oss','phi','llama2')]
stages='prepare counts panel assets pretrain depth dogma-score cohort build align chat-data modern geneformer-chat train freeze generate score'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage',choices=stages.split())
parser.add_argument('name',nargs='?')
parser.add_argument('--run',action='store_true')
args=parser.parse_args()
stage,name=args.stage,args.name
choices={'counts':['0','1','2'],'pretrain':encoders+['pca'],'depth':encoders+['pca'],
         'align':encoders,'train':pairs,'generate':pairs}
if name not in choices.get(stage,[None]):parser.error('Choose one of '+str(choices.get(stage)))
if not __debug__ or os.getenv('PYTHONOPTIMIZE'):parser.error('Run with assertions enabled')

def call(script,*argv,**env):
    assert script.is_file(),script
    command=[{'.py':sys.executable,'.sh':'bash','.R':'Rscript'}[script.suffix],str(script),*map(str,argv)]
    print('cd',script.parent,'&&',*(k+'='+v for k,v in env.items()),shlex.join(command),flush=True)
    if args.run:subprocess.run(command,cwd=script.parent,env={**os.environ,**env},check=True)

if stage in ('prepare','counts'):
    for seed in (range(3) if stage=='prepare' else [name]):
        call(prep/'nested.py',seed)
if stage in ('prepare','panel'):
    for number in ('03','04'):call(next(pre.glob(number+'*.py')))
    for seed in range(3):call(pre/'17_build_pretraining_umi_matrices.py','--seed',seed)
if stage=='assets':call(prep/'assets.py','encoders')
if stage=='pretrain':
    for i in range(42):
        if name=='pca':call(ext/'05_fit_pca_bases.py','--basis-index',i)
        elif name=='scgpt':
            for number in ('08','09'):call(next(ext.glob(number+'*.py')),'--model-index',i)
        else:
            for action in ('train','embed'):call(ext/('11_scvi_pipeline.py' if name=='scvi' else '12_geneformer_pipeline.py'),action,'--model-index',i)
    if name=='pca':call(ext/'06_project_dogma_pca.py',PRETRAINING_UMI_EXPECTED_COUNT='42')
if stage=='depth':
    script=pre/f'18_pretraining_umi_{name}.sh'
    if name=='geneformer':
        for seed in range(3):call(script,PRETRAINING_UMI_SEED=str(seed))
    else:call(script)
if stage=='dogma-score':
    call(ext/'14_scscale_heldout_pretraining.R')
    call(pre/'19_evaluate_pretraining_umi_scaling.R')
if stage in ('prepare','cohort'):
    call(prep/'assets.py','dictionaries')
    for step in ('selftest','select','download'):call(prep/'prepare.py',step)
    for seed in range(3):call(prep/'prepare.py','audit','--seed',seed)
    call(prep/'prepare.py','finalize')
if stage=='build':
    call(prep/'prepare.py','inventory')
    call(prep/'setup_alignment.py','--build')
    call(prep/'setup_alignment.py')
if stage=='align':
    if name=='geneformer':call(prep/'geneformer_setup.py')
    script=prep/('geneformer_worker.py' if name=='geneformer' else 'alignment_worker.py')
    call(script,name,'smoke')
    call(script,name,'align',*range(60))
if stage=='chat-data':
    call(prep/'assets.py','chat')
    call(chat/'scripts/prepare_chat.py')
    call(chat/'scripts/token_audit.py')
if stage=='modern':call(chat/'modern/prepare.py')
if stage=='geneformer-chat':
    call(chat/'geneformer/prepare.py')
    call(prep/'assets.py','llama')
if stage=='train':
    m,e=name.rsplit('-',1)
    directory={'mistral':'scripts','llama2':dict(zip(encoders,['llama2sg','llama2','llama2gf']))[e]}.get(m,'modern')
    for step in ('pilot','shared'):
        receipt=w/f'chat/runs/{name}/outputs/{step}'/('result.json' if step=='pilot' else 'COMPLETE.json')
        flag='gate_passed' if step=='pilot' else 'training_complete'
        if args.run and receipt.exists() and json.loads(receipt.read_text())[flag]:continue
        family=[] if m=='mistral' else ['llama' if m=='llama2' else m]
        call(chat/directory/'worker.py',*family,e,step)
        if args.run and (not receipt.exists() or not json.loads(receipt.read_text())[flag]):
            sys.exit('Segment incomplete. Resume the same pair.')
if stage=='freeze':call(root/'freeze_inputs.py')
if stage=='generate':call(inf/'worker.py',name,'infer')
if stage=='score':
    for folder in ('panelD_accuracy','accuracy_ceiling'):
        for script in ('collect','score'):call(inf/folder/(script+'.py'))
    for path in ('panelC_text12/embed','panelC_text12/measure','panelB_reference/maps','panelB_triptych/maps'):
        call(inf/(path+'.py'))
