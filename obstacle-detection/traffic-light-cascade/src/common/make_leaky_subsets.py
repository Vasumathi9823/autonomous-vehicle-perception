import os, re, yaml
R = "<PROJECT_ROOT>/Revision_2026"
B = "<PROJECT_ROOT>/DEFT_OD_Dataset_05_03"


def base(fn):
    m = re.match(r'(.+?)_(?:png|jpg|jpeg)\.rf\.', fn) or re.match(r'(.+?)\.rf\.', fn)
    return m.group(1) if m else fn


tr = {base(f) for f in os.listdir(B + '/train/images')}
te = sorted(os.listdir(B + '/test/images'))
ov = [f for f in te if base(f) in tr]
no = [f for f in te if base(f) not in tr]
print('test files', len(te), 'overlapping with a training source frame', len(ov), 'non-overlapping', len(no))
names = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light',
         'yellow-light', 'slow', 'traffic-light']
for tag, l in (('overlap', ov), ('nonoverlap', no)):
    p = f"{R}/data/leaky_test_{tag}.txt"
    open(p, 'w').write("\n".join(f"{B}/test/images/{f}" for f in l) + "\n")
    y = {'train': f"{B}/train/images", 'val': f"{B}/val/images", 'test': p, 'nc': 10, 'names': names}
    yaml.safe_dump(y, open(f"{R}/data/leaky_test_{tag}.yaml", 'w'), sort_keys=False)
