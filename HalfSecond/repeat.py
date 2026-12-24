"""Check whether a result depends on the simulated split. No recorded speech."""
import json
from pathlib import Path
import numpy as np
from engine import run
results = []
for seed in range(42,52):
    metrics,_ = run(seed=seed)
    results.append({k:v['exact_match'] for k,v in metrics['forced'].items()} | {'seed':seed})
diff = np.array([100*(r['learned']-r['loss_x_uncertainty']) for r in results])
print('Simulated only. Learned minus loss x uncertainty (percentage points)')
print('mean', diff.mean(), 'range', diff.min(), diff.max(), 'positive runs', (diff>1.e-8).sum())
Path('simulated_seeds.json').write_text(json.dumps(results,indent=2)+'\n')
