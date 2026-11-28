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
