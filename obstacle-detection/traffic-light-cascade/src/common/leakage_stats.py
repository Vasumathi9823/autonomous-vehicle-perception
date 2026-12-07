"""Exact leakage and label-change statistics (original merged splits vs. leakage-free corrected folds)."""
import os, re, glob, json
import numpy as np
base = "<PROJECT_ROOT>"
R = base + "/Revision_2026"
pat = re.compile(r'^(deft-hd-images|deft-object-detection|detf-traffic-sign-detection)_left_image_(\d+)_png\.rf\.')
patq = re.compile(r'^qcar_class_training_frame_(\d+)_')


def key(fn):
    m = pat.match(fn)
    if m:
        return (m.group(1), int(m.group(2)))
    m = patq.match(fn)
    if m:
        return ('qcar', int(m.group(1)))
    return ('other', fn)


out = {}
for name in ('DEFT_OD_Dataset_Fixed', 'DEFT_OD_Dataset_05_03'):
    d = f"{base}/{name}"
    if not os.path.isdir(d):
        continue
    sp = {s: [os.path.basename(f) for f in glob.glob(f"{d}/{s}/images/*")] for s in ('train', 'val', 'test')}
    kt = {s: {key(f) for f in v} for s, v in sp.items()}
    blk = lambda k: (k[0], k[1] // 20)
    bt = {blk(k) for k in kt['train']}
    r = {'files': {s: len(v) for s, v in sp.items()},
         'unique_source_frames': {s: len(v) for s, v in kt.items()},
         'test_files_sharing_source_frame_with_train': sum(1 for f in sp['test'] if key(f) in kt['train']),
         'test_files_in_train_20frame_block': sum(1 for f in sp['test'] if blk(key(f)) in bt),
         'val_files_sharing_source_frame_with_train': sum(1 for f in sp['val'] if key(f) in kt['train'])}
    out[name] = r
    print(name, json.dumps(r))

frames = [l.strip() for l in open(f"{R}/data/deft_v2/splits/all_frames.txt") if l.strip()]
chg_frames = chg_inst = n1 = n2 = 0
by_cls = {}
for p in frames:
    stem = os.path.basename(p).rsplit('.', 1)[0]
    rd = lambda dd: np.array([list(map(float, l.split())) for l in open(f"{R}/data/{dd}/labels/{stem}.txt") if l.strip()]).reshape(-1, 5)
    a, b = rd('deft_clean'), rd('deft_v2')
    n1 += len(a); n2 += len(b)
    keep = [any(int(y[0]) == int(x[0]) and np.allclose(y[1:], x[1:], atol=2e-3) for y in b) for x in a]
    chg_inst += len(a) - sum(keep)
    if len(a) != len(b) or not all(keep):
        chg_frames += 1
res = {'unique_frames': len(frames), 'frames_with_any_label_change': chg_frames, 'v1_instances': int(n1), 'v2_instances': int(n2),
       'v1_instances_absent_from_v2': int(chg_inst)}
out['label_change'] = res
print(json.dumps(res))
json.dump(out, open(f"{R}/results/leakage_stats.json", 'w'), indent=1)
