"""Evaluate six folds and display the unweighted per-speaker mean."""
from pathlib import Path
import subprocess
import sys
import json
import numpy as np
if len(sys.argv) != 2:
    raise SystemExit("Usage: python rotate.py data/fsdd/recordings")
rows = []
for fold in range(6):
    dest = Path('rotations')/str(fold)
    subprocess.run([sys.executable, str(Path(__file__).with_name('engine.py')),
                    '--recordings', sys.argv[1], '--fold',str(fold),'--out',str(dest)],check=True)
    r = json.loads((dest/'metrics.json').read_text())
    rows.append({'test':r['roles']['test'][0], 'before':r['before'],
                 **{k:v['exact_match'] for k,v in r['forced'].items()},
                 'oracle_optional':r['oracle_optional']})
means = {k:float(np.mean([row[k] for row in rows])) for k in rows[0] if k!='test'}
print(json.dumps(means,indent=2))
Path('rotations/summary.json').write_text(json.dumps(dict(folds=rows,means=means),indent=2)+'\n')
