"""Compare training recipes across development events; never touch final-test artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from train import load_tiles, train, scores, report

DEVELOPMENT = {'EMSR107', 'EMSR184', 'EMSR280'}

def run(directory, output):
    examples = [x for x in load_tiles(directory) if x[0].split('-')[0] in DEVELOPMENT]
    if {x[0].split('-')[0] for x in examples} != DEVELOPMENT:
        raise ValueError('All three development events are required')
    rows = []
    for epochs in (12, 24):
        for held in sorted(DEVELOPMENT):
            fit = [x for x in examples if not x[0].startswith(held+'-')]
            val = [x for x in examples if x[0].startswith(held+'-')]
            detector = train(fit, epochs)
            with torch.inference_mode():
                fit_p = detector(torch.tensor(np.stack([x[1] for x in fit])))[:,0].sigmoid().numpy()
                val_p = detector(torch.tensor(np.stack([x[1] for x in val])))[:,0].sigmoid().numpy()
            cutoff = max(np.arange(.05,.96,.025), key=lambda t: report(sum(scores(p>=t,y,v) for p,(_,_,y,v,_) in zip(fit_p,fit)))['iou'])
            baseline = max(np.arange(.15,.76,.025),key=lambda t:report(sum(scores(x[0]<t,y,v) for _,x,y,v,_ in fit))['iou'])
            rows.append(dict(epochs=epochs,event=held,training_tiles=len(fit),validation_tiles=len(val),model_cutoff=float(cutoff),threshold_cutoff=float(baseline),cnn=report(sum(scores(p>=cutoff,y,v) for p,(_,_,y,v,_) in zip(val_p,val))),baseline=report(sum(scores(x[0]<baseline,y,v) for _,x,y,v,_ in val))))
    averages = {str(e):float(np.mean([r['cnn']['iou'] for r in rows if r['epochs']==e])) for e in (12,24)}
    result={'scope':'Development only. France and Sweden excluded. No independent final score.', 'selection_metric':'Equal-event mean IoU', 'mean_iou':averages,'selected_epochs':int(max(averages,key=averages.get)),'folds':rows,'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('*.tif')) if p.name.split('-')[0] in DEVELOPMENT}}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('folds','input_sha256')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('--output',type=Path,default=Path('research/development.json'));args=parser.parse_args();run(args.directory,args.output)
