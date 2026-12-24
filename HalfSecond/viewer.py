"""Generate a self-contained inspection page for a completed run."""
from pathlib import Path
from html import escape
import json
import sys
import numpy as np


def make(directory):
    base = Path(directory)
    m = json.loads((base/'metrics.json').read_text(encoding='utf-8'))
    with np.load(base/'cases.npz', allow_pickle=False) as a:
        data = {k: a[k].round(4).tolist() for k in
                ['received','reference','sender_prediction','predicted_gain','lost',
                 'forced_learned','optional_learned','forced_loss_x_uncertainty','delta']}
    template = Path(__file__).with_name('template.html').read_text(encoding='utf-8')
    html = template.replace('MODE_LABEL',escape(m['mode']))
    html = html.replace('CASE_DATA',json.dumps(data,separators=(',',':'),allow_nan=False))
    html = html.replace('METRICS_DATA',json.dumps(m['forced'],allow_nan=False))
    (base/'explore.html').write_text(html,encoding='utf-8')


if __name__ == '__main__':
    make(sys.argv[1] if len(sys.argv)>1 else 'run')
