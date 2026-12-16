from model import *
import argparse,time

def snapshot(model,opt,step,best,cfg):return dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,best=best,config=cfg,rng=rng_state())
def save_head(model,p,cfg,step,metrics):save_pt(p,dict(model=model.state_dict(),config=cfg,step=step,validation=metrics))
def batches(seed):
 return [np.array_split(np.random.default_rng(seed+epoch*100003).permutation(8000),16) for epoch in range(125)]
def unit():
 torch.manual_seed(11);s=torch.randn(5,5,requires_grad=True);y=torch.arange(5);ref=.5*(fn.cross_entropy(s,y)+fn.cross_entropy(s.T,y));assert torch.allclose(loss_fn(s,y),ref)
 assert float(loss_fn(s,torch.zeros(5,dtype=torch.long)))==0
 y=torch.tensor([0,0,1,2,2]);loss=loss_fn(s,y);loss.backward();assert torch.isfinite(s.grad).all();p=torch.tensor([4,2,0,3,1]);assert torch.allclose(loss,loss_fn(s.detach()[p][:,p],y[p]));assert sum(p.numel() for p in Head().parameters())==461056
 print('LOSS AND ARCHITECTURE TESTS PASS',flush=True)
def smoke():
 out=B/'outputs/head_smoke';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 unit();cells,x,text=load_data(0);train=cells.split.eq('train').to_numpy();val=cells.split.eq('validation').to_numpy();assert train.sum()==8000 and val.sum()==5000
 seed_all(HEAD_SEEDS[0]);m=Head().cuda();opt=optimizer(m);xx=torch.as_tensor(x[train],device='cuda');y=torch.as_tensor(cells.loc[train,'target_id'].to_numpy(),device='cuda');t=torch.as_tensor(text['biobert'],device='cuda');t0=t.clone();x0=xx.clone();ix=batches(HEAD_SEEDS[0])[0];start=time.time()
 l0=update(m,opt,xx[ix[0]],y[ix[0]],t,0);save_pt(out/'resume_test.pt',snapshot(m,opt,1,float('inf'),{}));l1=update(m,opt,xx[ix[1]],y[ix[1]],t,1);after={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 z=torch.load(out/'resume_test.pt',map_location='cpu',weights_only=False);m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);restore_rng(z['rng']);l2=update(m,opt,xx[ix[1]],y[ix[1]],t,1);assert abs(l1-l2)<1e-6;assert all(torch.allclose(after[k],v.detach().cpu(),atol=1e-7,rtol=1e-6) for k,v in m.state_dict().items())
 assert torch.equal(t,t0) and torch.equal(xx,x0) and t.grad is None and xx.grad is None
 # A genuine update-timing sample; include complete 5,000-cell validation retrieval.
 torch.cuda.synchronize();clock=time.time()
 for step in range(2,22):
  ii=ix[step%16];update(m,opt,xx[ii],y[ii],t,step)
 torch.cuda.synchronize();seconds_per_update=(time.time()-clock)/20
 clock=time.time();v=project(m,x[val]);metrics=retrieval(v,cells.loc[val,'target_id'].to_numpy(),text['biobert']);validation_seconds=time.time()-clock
 save_head(m,out/'reload_test.pt',{},22,metrics);loaded=torch.load(out/'reload_test.pt',map_location='cpu',weights_only=False);m.load_state_dict(loaded['model']);assert np.array_equal(v,project(m,x[val]))
 estimated=(2000*seconds_per_update+21*validation_seconds)*2+120;assert estimated<3600,('Training may exceed requested hour',estimated)
 write(out/'COMPLETE.json',dict(status='PASS',resume_loss=[l1,l2],fixed_inputs_verified=True,checkpoint_reload_verified=True,seconds_per_update=seconds_per_update,validation_seconds=validation_seconds,estimated_run_seconds=estimated,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,seconds=time.time()-start));print('HEAD SMOKE PASS',flush=True)
def train(index):
 assert read(B/'outputs/head_smoke/COMPLETE.json')['status']=='PASS';r=read(B/'head_runs.json')[index];c=specs()[r['checkpoint_index']];out=R/r['run_id'];out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():print('ALREADY COMPLETE');return
 cells,x,text=load_data(r['checkpoint_index']);mask=cells.split.eq('train').to_numpy();vm=cells.split.eq('validation').to_numpy();assert mask.sum()==8000 and vm.sum()==5000
 cfg=dict(run=r,checkpoint=c,head_architecture='Linear128x512,LayerNorm512,GELU,Linear512x768,L2',temperature=.07,steps=2000,batch=500,lr=.001,warmup=100,weight_decay=.01,cohort_manifest_sha256=sha(D/'COMPLETE.json'),text_sha256=sha(F/'text.npz'),code_sha256=sha(B/'scripts_manifest.json'))
 if (out/'config.json').exists():assert read(out/'config.json')==cfg
 else:write(out/'config.json',cfg)
 seed_all(r['head_seed']);m=Head().cuda();opt=optimizer(m);xx=torch.as_tensor(x[mask],device='cuda');y=torch.as_tensor(cells.loc[mask,'target_id'].to_numpy(),device='cuda');target=torch.as_tensor(text['biobert'],device='cuda');order=batches(r['head_seed']);start_step=0;best=float('inf');latest=out/'latest.pt'
 if latest.exists():
  z=torch.load(latest,map_location='cpu',weights_only=False);assert z['config']==cfg;m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);start_step=z['step'];best=z['best'];restore_rng(z['rng']);del z
 else:
  metrics=retrieval(project(m,x[vm]),cells.loc[vm,'target_id'].to_numpy(),text['biobert']);write(out/'validation/step0000.json',dict(step=0,metrics=metrics));best=metrics['nll'];save_head(m,out/'best_head.pt',cfg,0,metrics);save_pt(latest,snapshot(m,opt,0,best,cfg))
 clock=time.time()
 for step in range(start_step,2000):
  ix=order[step//16][step%16];loss=update(m,opt,xx[ix],y[ix],target,step)
  if (step+1)%100==0:
   metrics=retrieval(project(m,x[vm]),cells.loc[vm,'target_id'].to_numpy(),text['biobert']);write(out/'validation'/f'step{step+1:04d}.json',dict(step=step+1,training_loss=loss,metrics=metrics,elapsed=time.time()-clock))
   if metrics['nll']<best:best=metrics['nll'];save_head(m,out/'best_head.pt',cfg,step+1,metrics)
   save_pt(latest,snapshot(m,opt,step+1,best,cfg));print('STEP',r['run_id'],step+1,'validation_nll',metrics['nll'],'elapsed',time.time()-clock,flush=True)
 if start_step==2000:metrics=read(out/'validation/step2000.json')['metrics']
 save_head(m,out/'final_head.pt',cfg,2000,metrics);write(out/'COMPLETE.json',dict(status='PASS',run=r,steps=2000,best_validation_nll=best,files={name:dict(path=str(out/name),sha256=sha(out/name),bytes=(out/name).stat().st_size) for name in ['best_head.pt','final_head.pt','latest.pt']}));print('TRAIN COMPLETE',r['run_id'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--index',type=int);ap.add_argument('--smoke',action='store_true');ap.add_argument('--unit',action='store_true');a=ap.parse_args()
 if a.unit:unit()
 elif a.smoke:smoke()
 else:train(a.index)
