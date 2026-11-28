"""Fixed spatial features and deterministic forest fit for the development candidate."""
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier

def features(x):
    return np.concatenate([x, (x[0]-x[1])[None], uniform_filter(x,size=(1,3,3)),uniform_filter(x,size=(1,9,9))]).reshape(7,-1).T

def fit(examples):
    rng=np.random.default_rng(42);xs=[];ys=[]
    for _,x,y,v,_ in examples:
        ids=np.flatnonzero(v.ravel());ids=rng.choice(ids,min(1024,len(ids)),replace=False)
        xs.append(features(x)[ids]);ys.append(y.ravel()[ids])
    forest=RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=20,class_weight='balanced',random_state=42,n_jobs=3)
    return forest.fit(np.concatenate(xs),np.concatenate(ys))

class ReplayDetector:
    def __init__(self,forest):self.forest=forest
    def __call__(self,batch):
        import torch
        output=[]
        for x in batch.numpy():
            probability=self.forest.predict_proba(features(x))[:,1].reshape(x.shape[1:])
            output.append(np.log(np.clip(probability,1e-6,1-1e-6)/np.clip(1-probability,1e-6,1)))
        return torch.tensor(np.stack(output)[:,None],dtype=torch.float32)

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import joblib
    from train import load_tiles
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,default=Path('research/refitted-context.joblib'))
    args=parser.parse_args()
    frozen=Path(__file__).resolve().parent/'context-model.joblib'
    if args.output.resolve()==frozen.resolve():raise ValueError('Do not overwrite the frozen final-test checkpoint')
    examples=[r for r in load_tiles(args.directory) if r[0].split('-')[0] in {'EMSR107','EMSR184','EMSR280'}]
    if {r[0].split('-')[0] for r in examples}!={'EMSR107','EMSR184','EMSR280'}:raise ValueError('All three training events are required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(fit(examples),args.output,compress=3)
