"""Set up local imports without requiring a checkout outside ipdps27/."""
import os
import sys
from pathlib import Path
PACKAGE=Path(__file__).resolve().parent.parent
SHARED=PACKAGE/'scripts/_shared'
sys.path[:0]=[str(SHARED),str(PACKAGE/'algorithms'),str(PACKAGE/'algorithms/slicewise')]
os.environ['PYTHONPATH']=os.pathsep.join(sys.path[:3]+([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))
os.environ.setdefault('SLICEWISE_CATALOG_CSV',str(PACKAGE/'data/input/catalog.csv'))
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('XDG_CACHE_HOME',str(PACKAGE/'outputs/.cache'))
os.environ.setdefault('MPLCONFIGDIR',str(PACKAGE/'outputs/.matplotlib'))

def output(path=None):
    p=Path(path).resolve() if path else PACKAGE/'outputs'
    if p==PACKAGE/'data' or (PACKAGE/'data') in p.parents:
        raise ValueError('Choose an output directory outside the archived data/ (inputs and results).')
    p.mkdir(parents=True,exist_ok=True)
    os.environ['SLICEWISE_OUTPUT_ROOT']=str(p)
    return p
