"""Training-label variants (validation/test labels are NEVER modified).

V_rule_parent : rule from the original paper - for every LED box that lies in no traffic-light parent box, add a parent
                box (class 9) centred on the LED with 1.3x its size.
V_drop_parent : remove the traffic-light parent class (9) from the training labels.
V_led_only    : keep only LED-state classes + parent removed (diagnostic for class competition).
"""
import os, sys, shutil
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
OUTV = R + r"\data\variants"


def read(f):
    return [list(map(float, l.split())) for l in open(f) if l.strip()]


def inside(led, par):
    return abs(led[1] - par[1]) <= par[3] / 2 and abs(led[2] - par[2]) <= par[4] / 2


def rule_parent(L):
    parents = [x for x in L if int(x[0]) == 9]
    out = list(L)
    for x in L:
        if int(x[0]) in (5, 6, 7) and not any(inside(x, p) for p in parents):
            out.append([9, x[1], x[2], min(1.0, x[3] * 1.3), min(1.0, x[4] * 1.3)])
    return out


def drop_parent(L):
    return [x for x in L if int(x[0]) != 9]


TRANSFORMS = {'rule_parent': rule_parent, 'drop_parent': drop_parent}


def build(variant, fold, transform=None):
    tr = [l.strip() for l in open(f"{D}/splits/fold{fold}_train.txt") if l.strip()]
    root = f"{OUTV}/{variant}_f{fold}"
    os.makedirs(root + "/images", exist_ok=True)
    os.makedirs(root + "/labels", exist_ok=True)
    tf = transform or TRANSFORMS[variant]
    n_changed = 0
    paths = []
    for p in tr:
        name = os.path.basename(p)
        stem = name.rsplit('.', 1)[0]
        dst_i = f"{root}/images/{name}"
        if not os.path.exists(dst_i):
            try:
                os.link(p, dst_i)
            except OSError:
                shutil.copy2(p, dst_i)
        L = read(f"{D}/labels/{stem}.txt")
        L2 = tf(L)
        n_changed += int(len(L2) != len(L))
        with open(f"{root}/labels/{stem}.txt", 'w') as fh:
            for x in L2:
                fh.write(f"{int(x[0])} " + " ".join(f"{v:.6f}" for v in x[1:]) + "\n")
        paths.append(dst_i.replace('\\', '/'))
    lst = f"{root}/train.txt"
    open(lst, 'w').write("\n".join(paths) + "\n")
    return lst, n_changed


if __name__ == '__main__':
    for v in sys.argv[1:]:
        for f in range(5):
            lst, n = build(v, f)
            print(v, f, 'files changed', n, lst)
