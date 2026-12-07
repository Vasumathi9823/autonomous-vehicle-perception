"""Figures for the manuscript: cascade schematic and the remedy comparison (reads results/pooled_eval.json)."""
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

R = r"<PROJECT_ROOT>\Revision_2026"
OUT = R + r"\manuscript\figures"
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})


def box(ax, x, y, w, h, text, fc='#f2f2f2', ec='#333333', fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=0.9, color='#333333'))


def cascade():
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 3.4); ax.axis('off')
    NL = chr(10)
    specs = [(0.1, 1.9, NL.join(['Frame', '(native size)']), '#ffffff'),
             (2.5, 2.5, NL.join(['Stage 1', 'YOLO11n, 640 px', 'confidence 0.02']), '#dbe9f6'),
             (5.6, 2.3, NL.join(['Proposals', '(at most K boxes)']), '#ffffff'),
             (8.5, 2.9, NL.join(['Native-pixel crop', 'side max(1.6 w, 64) px', 'resized to 160 px']), '#fdebd0'),
             (12.0, 1.7, NL.join(['Stage 2', 'YOLO11n', '160 px']), '#dbe9f6'),
             ]
    for x, w, t, fc in specs:
        box(ax, x, 1.0, w, 1.3, t, fc=fc, fs=6.6)
    for (x0, w0, _, _), (x1, _, _, _) in zip(specs[:-1], specs[1:]):
        arrow(ax, x0 + w0, 1.65, x1, 1.65)
    arrow(ax, 12.0 + 1.7, 1.65, 14.05, 1.65)
    box(ax, 14.05, 1.0, 1.05, 1.3, NL.join(['LED', 'boxes']), fc='#ffffff', fs=6.6)
    ax.text(7.6, 3.05, 'Final score = s2 x s1^beta;  stage-2 boxes are mapped back to the frame', ha='center', fontsize=6.8)
    ax.text(7.6, 0.4, 'Stage 2 is trained only on crops of the training frames of the same fold.', ha='center', fontsize=6.6, color='#444444')
    fig.savefig(OUT + '/fig_cascade_pipeline.pdf', bbox_inches='tight'); fig.savefig(OUT + '/fig_cascade_pipeline.png', dpi=250, bbox_inches='tight')


def remedies():
    P = json.load(open(R + r"\results\pooled_eval.json"))
    systems = [('base', 'Baseline'), ('p2', '+ stride-4 head'), ('bddinit', '+ BDD100K pretraining'), ('res960', '+ 960-px input'),
               ('cascade', 'Cascade'), ('bddcascade', 'Cascade + pretraining')]
    systems = [s for s in systems if s[0] in P['pooled']]
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    ys = list(range(len(systems)))[::-1]
    for y, (k, lab) in zip(ys, systems):
        v = P['pooled'][k]['LED_AP50']; lo, hi = P['bootstrap'][k]['LED']['ci95']
        ax.barh(y, v, height=0.52, color='#9fbfdc' if 'cascade' not in k else '#2e6da4', edgecolor='none', zorder=2)
        ax.plot([lo, hi], [y, y], color='#222222', lw=1.1, zorder=3)
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color='#222222', lw=1.1, zorder=3); ax.plot([hi, hi], [y - 0.12, y + 0.12], color='#222222', lw=1.1, zorder=3)
        ax.text(min(hi + 0.02, 0.97), y, f'{v:.2f}', va='center', ha='left', fontsize=7.2, color='#111111')
    ax.set_yticks(ys); ax.set_yticklabels([l for _, l in systems], fontsize=7.2)
    ax.set_xlim(0, 1.0); ax.set_xlabel('Mean LED AP@0.50 (pooled)')
    ax.grid(axis='x', color='#dddddd', lw=0.5, zorder=0); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT + r"\fig_remedies.pdf"); fig.savefig(OUT + r"\fig_remedies.png", dpi=250)


if __name__ == '__main__':
    cascade(); remedies(); print('figures written')
