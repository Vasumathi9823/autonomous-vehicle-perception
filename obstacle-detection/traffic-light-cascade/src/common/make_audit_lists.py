"""Create list files / yamls for the leave-two-folds-out audit models M_{a,a+2} (a = 0..4)."""
import os, json, re, yaml
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
fo = json.load(open(D + r"\splits\fold_assignment.json"))['fold_of_file']
NAMES = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car',
         'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']
os.makedirs(R + r"\data\audit", exist_ok=True)
K = 5


def key(f):
    return re.sub(r'\.rf\..*$', '', f)

for a in range(K):
    b = (a + 2) % K
    tr = sorted(f for f, k in fo.items() if k not in (a, b))
    # evaluation-style validation list: one copy per source frame of fold a (only monitoring, never used for selection)
    seen, va = set(), []
    for f in sorted(f for f, k in fo.items() if k == a):
        if key(f) not in seen:
            seen.add(key(f)); va.append(f)
    for nm, lst in (('train', tr), ('val', va)):
        with open(f"{R}/data/audit/M{a}_{b}_{nm}.txt", 'w') as fh:
            fh.writelines(f"{D}/images/{f}\n".replace('\\', '/') for f in lst)
    y = {'path': D.replace('\\', '/'), 'train': f"{R}/data/audit/M{a}_{b}_train.txt".replace('\\', '/'),
         'val': f"{R}/data/audit/M{a}_{b}_val.txt".replace('\\', '/'),
         'test': f"{R}/data/audit/M{a}_{b}_val.txt".replace('\\', '/'), 'nc': 10, 'names': NAMES}
    yaml.safe_dump(y, open(f"{R}/data/audit/M{a}_{b}.yaml", 'w'), sort_keys=False)
    print(f'M{a}_{b}: train {len(tr)} val {len(va)}')
