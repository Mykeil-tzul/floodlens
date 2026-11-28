"""Development-only spatial-context forest. Published CNN/final artifacts stay unchanged."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from context_model import features
from sklearn.ensemble import RandomForestClassifier
from train import load_tiles, scores, report
EVENTS={'EMSR107','EMSR184','EMSR280'}

def run(directory,output):
    examples=[r for r in load_tiles(directory) if r[0].split('-')[0] in EVENTS]
    if {r[0].split('-')[0] for r in examples} != EVENTS:raise ValueError('Three development events required')
    cache={r[0]:features(r[1]) for r in examples};folds=[]
    for held in sorted(EVENTS):
        rng=np.random.default_rng(42);xs=[];ys=[]
        fitting=[r for r in examples if not r[0].startswith(held+'-')]
        for name,x,y,valid,_ in fitting:
            ids=np.flatnonzero(valid.ravel());ids=rng.choice(ids,min(1024,len(ids)),replace=False)
            xs.append(cache[name][ids]);ys.append((y.ravel()[ids]==1).astype(int))
        clf=RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=20,class_weight='balanced',random_state=42,n_jobs=3)
        clf.fit(np.concatenate(xs),np.concatenate(ys))
        cutoff=max(np.arange(.15,.76,.025),key=lambda t:report(sum(scores(x[0]<t,y,v) for _,x,y,v,_ in fitting))['iou'])
        model_counts=np.zeros(3,dtype=int);base_counts=model_counts.copy()
        for name,x,y,valid,_ in examples:
            if not name.startswith(held+'-'):continue
            probability=clf.predict_proba(cache[name])[:,list(clf.classes_).index(1)].reshape(y.shape)
            model_counts+=scores(probability>=.5,y,valid);base_counts+=scores(x[0]<cutoff,y,valid)
        folds.append({'event':held,'context_forest':report(model_counts),'baseline':report(base_counts)})
    result={'scope':'Development selection only. No France or Sweden fitting/evaluation. No new final benchmark.', 'recipe':{'trees':80,'depth':10,'min_leaf':20,'pixels_per_training_tile':1024,'seed':42,'probability_cutoff':.5,'features':'VV, VH, difference, 3x3 and 9x9 means; normalized log radar'},'folds':folds,'equal_event_mean_iou':{key:float(np.mean([r[key]['iou'] for r in folds])) for key in ('context_forest','baseline')},'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('*.tif')) if p.name.split('-')[0] in EVENTS}}
    output.parent.mkdir(exist_ok=True,parents=True);output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['equal_event_mean_iou']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,default=Path('research/context-development.json'));a=p.parse_args();run(a.directory,a.output)
