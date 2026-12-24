"""Portable locations for the packaged experiments; no algorithm changes."""
import os
from pathlib import Path
PACKAGE = Path(__file__).resolve().parents[2]
NAMES = {'4.2':'target_quality','4.4':'joint','4.5':'ablation/controlled','4.7':'scalability',
         'trace':'trace','trace_refresh':'ablation/trace','e2':'transitions/saturation',
         'e2_required_headroom':'transitions/required_headroom',
         'e2_required_headroom_no_reuse':'transitions/no_reuse',
         'e2_trace_bridge_only':'transitions/bridge_only','transition_audit':'transitions/audit',
         'e3':'dag_scale'}
def root():
    p=os.environ.get('SLICEWISE_RESULT_ROOT')
    return Path(p).resolve() if p else PACKAGE/'data/result'

def input_path(name):
    """Archived experiment input, as opposed to results()'s saved output."""
    return PACKAGE/'data/input'/name
def results(name, legacy=''):
    first,sep,tail=name.partition('/')
    return root()/NAMES.get(first,first)/tail

def reports(name, legacy=''):
    p=Path(os.environ.get('SLICEWISE_OUTPUT_ROOT',str(PACKAGE/'outputs')))/'analysis'/name
    p.mkdir(parents=True,exist_ok=True)
    return p

def figures(name, legacy=''):
    p=Path(os.environ.get('SLICEWISE_OUTPUT_ROOT',str(PACKAGE/'outputs')))/'plots'/name
    p.mkdir(parents=True,exist_ok=True)
    return p

def quality_run():
    p=results('4.2')
    if (p/'summary.csv').exists():return p
    return Path((p/'latest_path.txt').read_text().strip())
