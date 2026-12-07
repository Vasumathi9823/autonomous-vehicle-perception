"""Figures for the repository: DEFT class statistics, ground truth montage, block diagram (rendered from the paper TikZ), copies of the paper result figures.
usage: python make_figures.py OUTDIR   (OUTDIR = .../obstacle-detection/figures)"""
import os, sys, glob, shutil, subprocess, random, collections
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r"<PROJECT_ROOT>"
R = ROOT + r"\Revision_2026"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
D = ROOT + r"\DEFT_OD_Dataset_Fixed"
NAMES = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']
COL = {'3-way-intersection': '#7a6ab0', '4-way-intersection': '#5a7ac0', 'stop': '#c0392b', 'pedestrian-crossing': '#e08a1e', 'car': '#b04aa0',
       'red-light': '#e63946', 'green-light': '#2a9d3c', 'yellow-light': '#f2c200', 'slow': '#ff8c00', 'traffic-light': '#555555'}


def stats():
    cnt = {s: collections.Counter() for s in ('train', 'val', 'test')}
    nimg = {}
    for s in cnt:
        fs = glob.glob(f"{D}\\{s}\\labels\\*.txt")
        nimg[s] = len(fs)
        for f in fs:
            for ln in open(f):
                p = ln.split()
                if p:
                    cnt[s][int(p[0])] += 1
    tot = sum(sum(c.values()) for c in cnt.values())
    print('images', nimg, 'instances', tot, {s: sum(c.values()) for s, c in cnt.items()})
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    left = np.zeros(len(NAMES))
    order = sorted(range(len(NAMES)), key=lambda i: -sum(cnt[s][i] for s in cnt))
    for s, hatch, alpha in (('train', None, 1.0), ('val', None, 0.65), ('test', None, 0.4)):
        vals = np.array([cnt[s][i] for i in order])
        ax.barh(range(len(order)), vals, left=left[:len(order)] if False else None, color='none')
    # stacked horizontal bars
    base = np.zeros(len(order))
    for s, alpha in (('train', 1.0), ('val', 0.65), ('test', 0.38)):
        vals = np.array([cnt[s][i] for i in order])
        ax.barh(range(len(order)), vals, left=base, color=[COL[NAMES[i]] for i in order], alpha=alpha, edgecolor='white', linewidth=0.6,
                label=f"{s} ({nimg[s]} images)")
        base += vals
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[i] for i in order], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel('Annotated instances', fontsize=9)
    for k, i in enumerate(order):
        ax.text(base[k] + 8, k, str(int(base[k])), va='center', fontsize=7.5)
    ax.set_title(f"DEFT: {sum(nimg.values()):,} images, {tot:,} instances, 10 classes", fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    ax.legend([plt.Rectangle((0, 0), 1, 1, color='#555', alpha=a) for a in (1.0, 0.65, 0.38)], l, fontsize=7.5, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig(OUT + r"\deft_class_distribution.png", dpi=200); plt.close(fig)


def montage(n=12, seed=3):
    imgs = sorted(glob.glob(f"{D}\\test\\images\\*.jpg"))
    random.Random(seed).shuffle(imgs)
    chosen, covered = [], set()
    for f in imgs:
        lf = f.replace('\\images\\', '\\labels\\').rsplit('.', 1)[0] + '.txt'
        cl = {int(l.split()[0]) for l in open(lf) if l.split()}
        if cl - covered and len(chosen) < n:
            chosen.append((f, lf)); covered |= cl
    for f in imgs:
        if len(chosen) >= n:
            break
        lf = f.replace('\\images\\', '\\labels\\').rsplit('.', 1)[0] + '.txt'
        if (f, lf) not in chosen:
            chosen.append((f, lf))
    tiles = []
    for f, lf in chosen:
        im = cv2.resize(cv2.imread(f), (480, 360), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        for l in open(lf):
            p = l.split()
            if len(p) < 5:
                continue
            c = int(p[0]); x, y, bw, bh = [float(v) for v in p[1:5]]
            x0, y0, x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)
            hexc = COL[NAMES[c]].lstrip('#'); bgr = tuple(int(hexc[i:i + 2], 16) for i in (4, 2, 0))
            pad = 4 if c in (5, 6, 7) else 0
            cv2.rectangle(im, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), bgr, 2, cv2.LINE_AA)
            cv2.putText(im, NAMES[c], (x0, max(y0 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2, cv2.LINE_AA)
        tiles.append(im)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
    cv2.imwrite(OUT + r"\deft_gt_montage.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('montage', len(tiles), 'tiles; classes covered', sorted(NAMES[c] for c in covered))


def block_diagram():
    tmp = R + r"\GitHub_Repo\build\tmp_bd"
    os.makedirs(tmp + r"\figures", exist_ok=True)
    for f in ('fig_block_diagram.tex', 'bd_car.jpg', 'bd_frame.jpg', 'bd_small.jpg', 'bd_crop.jpg'):
        shutil.copy(R + r"\Paper_SMC\figures\\" + f, tmp + r"\figures\\" + f)
    tex = (r"\documentclass[tikz,border=6pt]{standalone}" "\n" r"\usepackage{graphicx,amsmath,amssymb}" "\n"
           r"\usetikzlibrary{calc,arrows.meta,positioning,shapes.geometric}" "\n" r"\begin{document}" "\n"
           r"\input{figures/fig_block_diagram.tex}" "\n" r"\end{document}" "\n")
    open(tmp + r"\bd.tex", 'w').write(tex)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', 'bd.tex'], cwd=tmp, capture_output=True, text=True)
    print('pdflatex rc', r.returncode)
    import fitz
    doc = fitz.open(tmp + r"\bd.pdf")
    doc[0].get_pixmap(dpi=220).save(OUT + r"\block_diagram.png")
    shutil.copy(tmp + r"\bd.pdf", OUT + r"\block_diagram.pdf")
    shutil.rmtree(tmp, ignore_errors=True)


def copies():
    P = R + r"\Paper_SMC\figures\\"
    for src, dst in (('fig_results_v6.png', 'recall_and_accuracy_vs_computation.png'), ('fig_inputs_v6.png', 'input_width_examples.png'),
                     ('fig_testbed_v3.png', 'testbed_signal_heads.png'), ('bd_car.jpg', 'scaled_vehicle.jpg')):
        shutil.copy(P + src, OUT + "\\" + dst)


if __name__ == '__main__':
    stats(); montage(); block_diagram(); copies()
    print(sorted(os.listdir(OUT)))
