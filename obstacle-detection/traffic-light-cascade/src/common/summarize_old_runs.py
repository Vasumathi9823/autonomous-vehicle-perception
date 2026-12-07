import os, re, glob
import pandas as pd
B = r"<PROJECT_ROOT>"
pats = [B + r"\runs\detect\DEFT_Research\*\results.csv",
        B + r"\runs_comparison\detect\DEFT_Obstacle_detection_update\*\results.csv"]
rows = []
for pat in pats:
    for p in sorted(glob.glob(pat)):
        d = pd.read_csv(p)
        d.columns = [c.strip() for c in d.columns]
        a = open(os.path.join(os.path.dirname(p), 'args.yaml')).read()
        g = lambda k: (re.search(r'^%s: (.*)$' % k, a, re.M) or [None, ''])[1]
        data = g('data').replace('\\', '/').split('/')
        rows.append(dict(run=os.path.basename(os.path.dirname(p)), model=os.path.basename(g('model').replace('\\', '/')),
                         data='/'.join(data[-3:-1]), epochs=f"{len(d)}/{g('epochs')}",
                         best_mAP50=round(d['metrics/mAP50(B)'].max(), 3), last_mAP50=round(d['metrics/mAP50(B)'].iloc[-1], 3),
                         best_mAP50_95=round(d['metrics/mAP50-95(B)'].max(), 3)))
print(pd.DataFrame(rows).to_string(index=False))
