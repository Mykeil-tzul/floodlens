"""One-shot evaluation of frozen forest on preregistered EMSR501 sample."""
import argparse,hashlib,json
from pathlib import Path
import joblib
from context_model import ReplayDetector
from train import export_replay,load_tiles
ROOT=Path(__file__).resolve().parent

def run(directory):
    plan=json.loads((ROOT/'context-final-plan.json').read_text())
    checkpoint=ROOT/'context-model.joblib'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=plan['checkpoint_sha256']:raise ValueError('Frozen model hash differs')
    examples=load_tiles(directory)
    if not examples or len(examples)>plan['tiles'] or any(not r[0].startswith(plan['event']+'-') for r in examples):raise ValueError('Wrong final sample')
    # The archive has only six paired tiles for this activation. The frozen sampler
    # explicitly uses min(requested, available); record actual coverage transparently.
    if len(examples)!=6:raise ValueError('Expected all six available paired EMSR501 tiles')
    metrics,tiles=export_replay(examples,ROOT/'site',ReplayDetector(joblib.load(checkpoint)),plan['threshold_cutoff'],plan['probability_cutoff'])
    result={**plan,'title':'Albania floods · February 2021','model_label':'Spatial-context forest','test':len(examples),'coverage_note':'Requested 30; archive contains six paired tiles. All six were evaluated.','metrics':metrics,'tiles':tiles,'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('*.tif'))}}
    (ROOT/'site/context-final-results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(metrics,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();run(a.directory)
