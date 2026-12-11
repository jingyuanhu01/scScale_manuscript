from pathlib import Path
import csv,json
H=Path(__file__).resolve().parent;R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);p=R/'STATE/convergence';rows=list(csv.DictReader((p/'training.csv').open()));last=(len(rows)//10)*10
anchor=None;anchor_epoch=None;blocks=[]
for end in range(10,last+1,10):
 b=rows[end-10:end];v=sum(float(r['training_rmse']) for r in b)/10;loss=sum(float(r['loss']) for r in b)/10
 if anchor is None or v<=anchor*.99:anchor=v;anchor_epoch=end
 blocks.append(dict(epoch=end,rmse=v,loss=loss,anchor=anchor,last_meaningful_improvement_epoch=anchor_epoch))
a,b=blocks[-2:];delta=abs(b['loss']-a['loss'])/abs(a['loss']);ready=last-anchor_epoch>=30 and delta<.005
receipt=dict(current_completed_epoch=int(rows[-1]['epoch']),last_block_epoch=last,anchor_epoch=anchor_epoch,epochs_without_meaningful_improvement=last-anchor_epoch,loss_relative_change=delta,practical_plateau=ready,recent_blocks=blocks[-5:]);(H/'PRACTICAL_PLATEAU_ASSESSMENT.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
