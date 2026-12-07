"""Generate manuscript/numbers.tex (numeric macros) and manuscript/tables/*_body.tex from the result files.
Every number quoted in the manuscript text or tables comes from here.  Missing (not yet finished) experiments produce
the marker 'n/a' so that the manuscript still compiles.   usage: python build_numbers_tables.py"""
import os, json, glob, collections
import numpy as np
from scipy import stats

R = r"<PROJECT_ROOT>\Revision_2026"
M = R + r"\manuscript"
os.makedirs(M + r"\tables", exist_ok=True)
RES = R + r"\results"
NAMES10 = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']
PRETTY = {'3-way-intersection': '3 way intersection', '4-way-intersection': '4 way intersection', 'stop': 'Stop sign', 'pedestrian-crossing': 'Pedestrian crossing',
          'car': 'Car (obstacle)', 'red-light': 'Red light', 'green-light': 'Green light', 'yellow-light': 'Yellow light', 'slow': 'Slow / advisory',
          'traffic-light': 'Traffic light housing'}
MAC = collections.OrderedDict()


def J(name):
    p = f"{RES}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def f2(x):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def f3(x):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def sg2(x):
    if x is None:
        return 'n/a'
    t = f"{x:+.2f}"
    return ('\mbox{$-$' + t[1:] + '}') if t[0] == '-' else t


def sg3(x):
    return 'n/a' if x is None else f"{x:+.3f}"


def sg3m(x):
    t = f"{x:+.3f}"
    return ('\mbox{$-$' + t[1:] + '}') if t[0] == '-' else t


def mac(name, val):
    MAC[name] = str(val)


def write(name, text):
    open(f"{M}/tables/{name}.tex", 'w', encoding='utf-8').write(text)


# ---------------------------------------------------------------- dataset / forensics ----------------------------------
sd = J('size_distribution_v2.json')
mac('numDeftMedian', f"{sd['deft_median']:.1f}"); mac('numBddMedian', f"{sd['bdd_median']:.1f}")
mac('numDeftBelow', f"{100*sd['frac_below_16px_deft']:.0f}"); mac('numBddBelow', f"{100*sd['frac_below_16px_bdd']:.0f}")
mac('numKS', f"{sd['ks_stat']:.2f}")
lk = J('leakage_stats.json')
fx = lk['DEFT_OD_Dataset_Fixed']
mac('numLeakFiles', fx['test_files_sharing_source_frame_with_train']); mac('numLeakBlock', fx['test_files_in_train_20frame_block'])
mac('numPctLeak', f"{100*fx['test_files_sharing_source_frame_with_train']/fx['files']['test']:.0f}")
lc = lk['label_change']
mac('numFrameChg', lc['frames_with_any_label_change']); mac('numPctFrameChg', f"{100*lc['frames_with_any_label_change']/lc['unique_frames']:.1f}")
mac('numInstChg', lc['v1_instances_absent_from_v2']); mac('numInstOrig', f"{lc['v1_instances']:,}".replace(',', '{,}'))
ls2, ls1 = J('label_stats_v2.json'), J('label_stats_raw_v1.json')
mac('numInstTotal', f"{sum(ls2['instances'].values()):,}".replace(',', '{,}'))
mac('numOrphanOrig', f"{ls1['led_orphan_pct']:.1f}"); mac('numOrphanNew', f"{ls2['led_orphan_pct']:.1f}")
mac('numHousOne', ls2['tlight_with_n_leds']['1']); mac('numHousTot', ls2['instances']['tlight'])

# class counts table
order = [('3way', '3 way intersection'), ('4way', '4 way intersection'), ('stop', 'Stop sign'), ('pedx', 'Pedestrian crossing'), ('car', 'Car (obstacle)'),
         ('red', 'Red light'), ('green', 'Green light'), ('yellow', 'Yellow light'), ('slow', 'Slow / advisory'), ('tlight', 'Traffic light housing')]
rows = ["\\begin{tabular}{lrlr}", "\\toprule", "Class & Instances & Class & Instances \\\\", "\\midrule"]
for i in range(5):
    a, b = order[i], order[i + 5]
    rows.append(f"{a[1]} & {ls2['instances'][a[0]]} & {b[1]} & {ls2['instances'][b[0]]} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write('tab_classcounts_body', "\n".join(rows))

# consistency table
rows = ["\\begin{tabular}{lcc}", "\\toprule", "Check & Original labels & Corrected labels \\\\", "\\midrule",
        f"LED boxes without enclosing housing & {ls1['led_orphan']} of {ls1['led_total']} ({ls1['led_orphan_pct']:.1f}\\%) & {ls2['led_orphan']} of {ls2['led_total']} ({ls2['led_orphan_pct']:.1f}\\%) \\\\",
        f"Housing boxes with exactly one LED & {ls1['tlight_with_n_leds'].get('1', 0)} of {ls1['instances']['tlight']} & {ls2['tlight_with_n_leds']['1']} of {ls2['instances']['tlight']} \\\\",
        f"Housing boxes with no LED & {ls1['tlight_with_n_leds'].get('0', 0)} & {ls2['tlight_with_n_leds'].get('0', 0)} \\\\",
        "\\bottomrule", "\\end{tabular}"]
write('tab_consistency_body', "\n".join(rows))

# audit
ae = J('audit_eval.json')
tp, fn, fp = ae['overall']['tp'], ae['overall']['fn'], ae['overall']['fp']
mac('numAuditFlagged', tp + fp); mac('numAuditTP', tp); mac('numAuditPrec', f2(tp / (tp + fp))); mac('numAuditRec', f2(tp / (tp + fn)))
r = ae['red']
mac('numAuditRedPrec', f2(r['tp'] / (r['tp'] + r['fp'])))
mac('numAuditRedRec', f2(r['tp'] / (r['tp'] + r['fn'])))

# ---------------------------------------------------------------- Ultralytics fold results ----------------------------------
def fold_results(prefix):
    out = []
    for t in range(5):
        d = J(f"{prefix}{t}.json")
        if d is not None:
            out.append(d.get('test', d))
    return out


def led(d):
    return float(np.mean([d[f'AP50_{c}-light'] for c in ('red', 'green', 'yellow')]))


V1 = fold_results('base_y11n_f'); V1on = fold_results('v1onv2_f'); V2 = fold_results('v2_base_f')


def msd(L, f):
    x = np.array([f(d) for d in L]); return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def paired(A, B, f):
    d = np.array([f(b) - f(a) for a, b in zip(A, B)]); n = len(d)
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() - h, d.mean() + h, stats.ttest_1samp(d, 0).pvalue, int((d > 0).sum())


mac('numMapV', f2(msd(V1on, lambda d: d['mAP50'])[0])); mac('numMapW', f2(msd(V2, lambda d: d['mAP50'])[0]))
mac('numLedV', f2(msd(V1on, led)[0])); mac('numLedW', f2(msd(V2, led)[0])); mac('numLedCorr', f2(msd(V2, led)[0])); mac('numLedOrig', f2(msd(V1on, led)[0]))
mac('numGreenW', f2(msd(V2, lambda d: d['AP50_green-light'])[0])); mac('numHousAP', f2(msd(V2, lambda d: d['AP50_traffic-light'])[0]))
dm = paired(V1on, V2, lambda d: d['mAP50']); dl = paired(V1on, V2, led)
mac('numDMapLabel', sg2(dm[0])); mac('numDMapLabelCI', f"{sg2(dm[1])} to {sg2(dm[2])}"); mac('numDLedLabel', sg2(dl[0])); mac('numDLedLabelCI', f"{sg2(dl[1])} to {sg2(dl[2])}")
mac('numFoldsMapImp', dm[4]); mac('numFoldsLedImp', dl[4])
mac('numPMapLabel', f"{dm[3]:.3f}"); mac('numPLedLabel', f"{dl[3]:.3f}")

# per-class table
rows = ["\\begin{tabular}{lccc}", "\\toprule", "Class & Orig.\\ / orig. labels & Orig.\\ / corr. labels & Corr.\\ / corr. labels \\\\", "\\midrule"]
for c in NAMES10:
    k = f'AP50_{c}'
    cells = [f"{msd(L, lambda d: d[k])[0]:.3f}" for L in (V1, V1on, V2)]
    rows.append(f"{PRETTY[c]} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("\\textbf{Mean LED AP@.50} & " + " & ".join(f"\\textbf{{{msd(L, led)[0]:.3f}}}" for L in (V1, V1on, V2)) + " \\\\")
rows.append("\\textbf{mAP@.50 (10 classes)} & " + " & ".join(f"\\textbf{{{msd(L, lambda d: d['mAP50'])[0]:.3f}}}" for L in (V1, V1on, V2)) + " \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write('tab_perclass_body', "\n".join(rows))
red_gain = msd(V2, lambda d: d['AP50_red-light'])[0] - msd(V1on, lambda d: d['AP50_red-light'])[0]
mac('numRedGain', sg2(red_gain))

# leakage table
leaks = [J(f'leaky_orig_s{s}.json')['test'] for s in (0, 1)]
cols = lambda L, f: f"{np.mean([f(d) for d in L]):.3f}"
colsd = lambda L, f: f"{msd(L, f)[0]:.3f} $\\pm$ {msd(L, f)[1]:.3f}"
rows = ["\\begin{tabular}{lccccc}", "\\toprule", "Protocol & mAP@.50 & LED AP & Red & Green & Yellow \\\\", "\\midrule",
        "Original split (2 seeds) & " + " & ".join(cols(leaks, f) for f in (lambda d: d['mAP50'], led, lambda d: d['AP50_red-light'], lambda d: d['AP50_green-light'], lambda d: d['AP50_yellow-light'])) + " \\\\",
        "Grouped five fold & " + " & ".join(colsd(V1, f) for f in (lambda d: d['mAP50'], led, lambda d: d['AP50_red-light'], lambda d: d['AP50_green-light'], lambda d: d['AP50_yellow-light'])) + " \\\\",
        "\\bottomrule", "\\end{tabular}"]
write('tab_leak_body', "\n".join(rows))
mac('numLeakMap', f2(np.mean([d['mAP50'] for d in leaks]))); mac('numLeakLed', f2(np.mean([led(d) for d in leaks])))
mac('numCleanMap', f2(msd(V1, lambda d: d['mAP50'])[0])); mac('numCleanLed', f2(msd(V1, led)[0]))
mac('numLeakGap', f2(np.mean([led(d) for d in leaks]) - msd(V1, led)[0]))

# ---------------------------------------------------------------- pooled systems ------------------------------------------
P = J('pooled_eval.json')
SYS = [('base', 'Base', 'Baseline (COCO init, 640 px)'), ('p2', 'Ptwo', '+ stride 4 head'), ('bddinit', 'Bdd', '+ BDD100K traffic light pretraining'),
       ('res960', 'Res', '+ 960 pixel input'), ('cascade', 'Casc', 'Cascade (stage 1 = baseline)'), ('bddcascade', 'BddCasc', 'Cascade (stage 1 = pretrained)')]
if P:
    for key, nm, _ in SYS:
        if key not in P['pooled']:
            continue
        p, b = P['pooled'][key], P['bootstrap'][key]
        mac(f'numLed{nm}', f2(p['LED_AP50'])); mac(f'numLed{nm}Lo', f2(b['LED']['ci95'][0])); mac(f'numLed{nm}Hi', f2(b['LED']['ci95'][1]))
        mac(f'numRed{nm}', f2(p['AP50_red'])); mac(f'numGreen{nm}', f2(p['AP50_green'])); mac(f'numYellow{nm}', f2(p['AP50_yellow']))
        mac(f'numHouse{nm}', f2(p['AP50_tlight'])); mac(f'numMapAll{nm}', f2(p['mAP50_all10'])); mac(f'numLedStrict{nm}', f2(p['LED_AP50_95']))
    for a, b_, nm in (('cascade', 'base', 'CascBase'), ('bddinit', 'base', 'BddBase'), ('res960', 'base', 'ResBase'), ('p2', 'base', 'PtwoBase'),
                      ('cascade', 'bddinit', 'CascBdd'), ('cascade', 'res960', 'CascRes'), ('bddcascade', 'cascade', 'BddCascCasc')):
        pr = P['paired'].get(f'{a}-{b_}') or {}
        if not pr:
            continue
        for k, kk in (('LED', 'Led'), ('green', 'Green'), ('red', 'Red'), ('yellow', 'Yellow')):
            mac(f'numD{kk}{nm}', sg2(pr[k]['diff'])); mac(f'numD{kk}{nm}Lo', sg2(pr[k]['ci95'][0])); mac(f'numD{kk}{nm}Hi', sg2(pr[k]['ci95'][1]))
    rows = ["\\begin{tabular}{lcccccc}", "\\toprule",
            "System & Red & Green & Yellow & Mean LED [95\\% CI] & Housing & $\\Delta$ LED vs.\\ baseline [95\\% CI] \\\\", "\\midrule"]
    for key, nm, label in SYS:
        if key not in P['pooled']:
            continue
        p, b = P['pooled'][key], P['bootstrap'][key]
        if key == 'base':
            dcell = 'reference'
        else:
            pr = P['paired'][f'{key}-base']['LED']; dcell = f"{pr['diff']:+.3f} [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}]"
        rows.append(f"{label} & {p['AP50_red']:.3f} & {p['AP50_green']:.3f} & {p['AP50_yellow']:.3f} & \\textbf{{{p['LED_AP50']:.3f}}} [{b['LED']['ci95'][0]:.3f}, {b['LED']['ci95'][1]:.3f}] & {p['AP50_tlight']:.3f} & {dcell} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_remedies_body', "\n".join(rows))

# ---------------------------------------------------------------- decision analysis ---------------------------------------
D = J('decision_analysis_v2.json')
if D:
    def cell(x):
        return f"{100*x[0]:.1f} [{100*x[1]:.1f}, {100*x[2]:.1f}]"
    names = [('v2base', 'Baseline'), ('v2bddinit', '+ BDD100K pretraining'), ('v2res960', '+ 960 pixel input'), ('v2cascade', 'Cascade'), ('v2bddcascade', 'Cascade + pretraining')]
    rows = ["\\begin{tabular}{llcccc}", "\\toprule", "System & $\\tau$ & False go (\\%) & False stop (\\%) & Red correct (\\%) & Yellow correct (\\%) \\\\", "\\midrule"]
    for tag, lab in names:
        if tag not in D:
            continue
        for tau in ('0.1', '0.35'):
            r_ = D[tag][tau]
            rows.append(f"{lab if tau == '0.1' else ''} & {tau} & {cell(r_['false_go'])} & {cell(r_['false_stop_green'])} & {cell(r_['red_correct'])} & {100*r_['yellow_correct'][0]:.1f} \\\\")
        rows.append("\\addlinespace[2pt]")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_decision_body', "\n".join(rows))
    mac('numFgBase', f"{100*D['v2base']['0.1']['false_go'][0]:.0f}"); mac('numFgCasc', f"{100*D['v2cascade']['0.1']['false_go'][0]:.1f}")
    mac('numFgBaseLo', f"{100*D['v2base']['0.1']['false_go'][1]:.0f}"); mac('numFgBaseHi', f"{100*D['v2base']['0.1']['false_go'][2]:.0f}")
    mac('numFgCascLo', f"{100*D['v2cascade']['0.1']['false_go'][1]:.1f}"); mac('numFgCascHi', f"{100*D['v2cascade']['0.1']['false_go'][2]:.1f}")
    mac('numFgBaseDeployed', f"{100*D['v2base']['0.35']['false_go'][0]:.0f}"); mac('numFgCascDeployed', f"{100*D['v2cascade']['0.35']['false_go'][0]:.1f}")
    mac('numFsBase', f"{100*D['v2base']['0.1']['false_stop_green'][0]:.0f}"); mac('numFsCasc', f"{100*D['v2cascade']['0.1']['false_stop_green'][0]:.1f}")
    mac('numNRed', D['v2base']['0.1']['n_red_frames']); mac('numNGreen', D['v2base']['0.1']['n_green_frames'])

# ---------------------------------------------------------------- analysis_v2 ---------------------------------------------
A = J('analysis_v2.json')
if A:
    bs = A['by_size']['base']
    ea = [x for x in bs['median_center_error_px_input'] if x is not None]; er = [x for x in bs['median_rel_error'] if x is not None]
    mac('numErrMin', f"{min(ea):.1f}"); mac('numErrMax', f"{max(ea):.1f}")
    rel_all = bs['median_rel_error']
    mac('numRelSmall', f"{100*rel_all[0]:.0f}\\%"); mac('numRelMid', f"{100*float(np.mean(rel_all[2:4])):.0f}\\%")
    mac('numSlope', f"{bs['loglog_slope_abs_err_vs_size']:.2f}")
    labs = [x.replace('-', ' to ').replace('>=', '$\\geq$') for x in A['size_bins']]
    sysn = [('base', 'Baseline'), ('bddinit', 'Pretrained'), ('res960', '960 px'), ('cascade', 'Cascade')]
    rows = ["\\begin{tabular}{l" + "c" * len(labs) + "}", "\\toprule", "Size (px at 640 input) & " + " & ".join(labs) + " \\\\", "LED boxes & " + " & ".join(str(n) for n in A['size_counts']) + " \\\\", "\\midrule",
            "\\multicolumn{" + str(len(labs) + 1) + "}{l}{\\emph{Recall at confidence $\\geq 0.25$}} \\\\"]
    for k, lab in sysn:
        if k in A['by_size']:
            rows.append(f"{lab} & " + " & ".join(f2(x) for x in A['by_size'][k]['recall_conf0.25']) + " \\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{" + str(len(labs) + 1) + "}{l}{\\emph{Recall at any confidence}} \\\\")
    for k, lab in sysn:
        if k in A['by_size']:
            rows.append(f"{lab} & " + " & ".join(f2(x) for x in A['by_size'][k]['recall_any_conf']) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_size_body', "\n".join(rows))
    # confidence table
    rows = ["\\begin{tabular}{llcccc}", "\\toprule", "System & Class & Recall (any) & Recall ($\\geq$0.25) & Recall ($\\geq$0.5) & Conf.\\ median [IQR] \\\\", "\\midrule"]
    for k, lab in (('base', 'Baseline'), ('cascade', 'Cascade')):
        for c in ('red', 'green', 'yellow'):
            v = A['confidence'][k][c]; q = v['conf_p25_median_p75']
            rows.append(f"{lab if c == 'red' else ''} & {c.capitalize()} & {v['recall_any']:.2f} & {v['recall@0.25']:.2f} & {v['recall@0.5']:.2f} & {q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}] \\\\")
        rows.append("\\addlinespace[2pt]")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_confidence_body', "\n".join(rows))
    rs = A.get('resolution_subsets')
    if rs:
        mac('numHdFrames', rs['n_frames_hd']); mac('numLowFrames', rs['n_frames_640'])
        mac('numHdMedian', f"{rs['median_led_size_hd']:.1f}"); mac('numLowMedian', f"{rs['median_led_size_640']:.1f}")
        for k, nm in (('base', 'Base'), ('bddinit', 'Bdd'), ('res960', 'Res'), ('cascade', 'Casc')):
            mac(f'numHd{nm}', f2(A['led_ap50_by_resolution_subset'][k]['hd'])); mac(f'numLow{nm}', f2(A['led_ap50_by_resolution_subset'][k]['640']))
    tb = A['led_ap50_by_tercile']
    for k, nm in (('base', 'Base'), ('cascade', 'Casc'), ('bddinit', 'Bdd'), ('res960', 'Res')):
        for i, t in enumerate(('Dark', 'Mid', 'Bright')):
            mac(f'numTerc{t}{nm}', f2(tb[k][i]))

# ---------------------------------------------------------------- zero-shot / fine-tuning -------------------------------
ARCH = [('yolov8n', 'YOLOv8n'), ('yolov10n', 'YOLOv10n'), ('yolo11n', 'YOLOv11n'), ('rtdetr-l', 'RT-DETR-L')]
SRC = [('BDD100K', 'BDD100K'), ('TT100K', 'GTSDB+STL'), ('IDD', 'IDD'), ('BFMC', 'BFMC')]
zs = {(a, s): J(f'zs_{a}_{s}.json') for a, _ in ARCH for s, _ in SRC}
if all(v is not None for v in zs.values()):
    allm = [v['test']['mAP50'] for v in zs.values()]
    mac('numZsMax', f"{max(allm):.2f}")
    mac('numZsLed', f"{max(np.mean([v['test'].get(f'AP50_{c}-light', 0) for c in ('red', 'green', 'yellow')]) for v in zs.values()):.2f}")
    rows = ["\\begin{tabular}{lcccc}", "\\toprule", "Architecture & BDD100K & GTSDB+STL & IDD & BFMC \\\\", "\\midrule"]
    for a, an in ARCH:
        rows.append(f"{an} & " + " & ".join(f3(zs[(a, s)]['test']['mAP50']) for s, _ in SRC) + " \\\\")
    rows.append("\\midrule")
    rows.append("Mean & " + " & ".join(f3(np.mean([zs[(a, s)]['test']['mAP50'] for a, _ in ARCH])) for s, _ in SRC) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_zs_body', "\n".join(rows))
    # obstacle (car) table
    rows = ["\\begin{tabular}{lc}", "\\toprule", "Evaluation & Car AP@.50 \\\\", "\\midrule"]
    for a, an in ARCH:
        t = zs[(a, 'BDD100K')]['test']
        rows.append(f"Zero shot, {an} & {t.get('AP50_car', 0):.3f} \\\\")
    FTB = fold_results('v2_base_f')
    if FTB:
        m_, s_ = msd(FTB, lambda d: d['AP50_car'])
        rows.append(f"Trained on \\deftname{{}}2, YOLOv11n (5 folds) & {m_:.3f} $\\pm$ {s_:.3f} \\\\")
        mac('numCarFT', f"{m_:.2f}")
    else:
        rows.append("Trained on \\deftname{}2, YOLOv11n (5 folds) & n/a \\\\")
        mac('numCarFT', 'n/a')
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_obstacle_body', "\n".join(rows))
    cz = [zs[(a, 'BDD100K')]['test'].get('AP50_car', 0) for a, _ in ARCH]
    mac('numCarZsLo', f"{min(cz):.2f}"); mac('numCarZsHi', f"{max(cz):.2f}")
    # JSD vs zero-shot mean
    jsd = {'BDD100K': 0.038, 'TT100K': 0.078, 'IDD': 0.084, 'BFMC': 0.357}
    zm = {s: np.mean([zs[(a, s)]['test']['mAP50'] for a, _ in ARCH]) for s, _ in SRC}
    rho = stats.spearmanr([jsd[s] for s, _ in SRC], [zm[s] for s, _ in SRC])[0]
    mac('numRhoJsdZs', sg2(rho))
    for s, nm in (('BDD100K', 'Bdd'), ('TT100K', 'Gtsdb'), ('IDD', 'Idd'), ('BFMC', 'Bfmc')):
        mac('numZsMean' + nm, f"{zm[s]:.3f}")
    cov = {'BDD100K': 4, 'TT100K': 7, 'IDD': 3, 'BFMC': 6}
    mac('numRhoCovZs', f"{stats.spearmanr([cov[s] for s, _ in SRC], [zm[s] for s, _ in SRC])[0]:.2f}")

FT_ROWS = [('YOLOv11n, COCO init (baseline)', 'v2_base_f'), ('YOLOv11n, BDD100K traffic-light pretraining (this paper)', 'v2_bddinit_f'),
           ('YOLOv11n from BDD100K', 'v2_ftBDD100K_f'), ('YOLOv11n from GTSDB+STL', 'v2_ftTT100K_f'), ('YOLOv11n from IDD', 'v2_ftIDD_f'), ('YOLOv11n from BFMC', 'v2_ftBFMC_f'),
           ('YOLOv8n from GTSDB+STL', 'v2_ft8TT100K_f')]
rows = ["\\begin{tabular}{lcccccc}", "\\toprule", "Initialisation & mAP@.50 & LED AP & Red & Green & Yellow & Housing \\\\", "\\midrule"]
have = {}
for lab, pref in FT_ROWS:
    L = fold_results(pref)
    if len(L) == 5:
        have[pref] = L
        rows.append(f"{lab} & " + " & ".join(colsd(L, f) for f in (lambda d: d['mAP50'], led, lambda d: d['AP50_red-light'], lambda d: d['AP50_green-light'], lambda d: d['AP50_yellow-light'], lambda d: d['AP50_traffic-light'])) + " \\\\")
    else:
        rows.append(f"{lab} & \\multicolumn{{6}}{{c}}{{pending ({len(L)}/5 folds)}} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write('tab_ft_body', "\n".join(rows))
for pref, nm in (('v2_ftTT100K_f', 'ElevenTT'), ('v2_ft8TT100K_f', 'EightTT')):
    if pref in have:
        mac(f'numMapEven' if False else f'numMap{nm}', f2(msd(have[pref], lambda d: d['mAP50'])[0]))
    else:
        mac(f'numMap{nm}', 'n/a')
if 'v2_ftTT100K_f' in have and 'v2_ft8TT100K_f' in have:
    d = paired(have['v2_ft8TT100K_f'], have['v2_ftTT100K_f'], lambda d: d['mAP50'])
    mac('numMapDiffEleven', f"{d[0]:+.3f} (95\\% interval {d[1]:+.3f} to {d[2]:+.3f})")
else:
    mac('numMapDiffEleven', 'n/a')

# ---------------------------------------------------------------- cost / latency -------------------------------------------
T, Lt = J('topk_ablation.json'), J('latency.json')
if T and Lt:
    rows = ["\\begin{tabular}{lccc}", "\\toprule", "System & Fold-mean LED AP@.50 & Latency (ms) & Mean crops / frame \\\\", "\\midrule",
            f"Plain 640 px & {msd([{'x': v} for v in P['per_fold']['base'].values()] if False else [{'x': P['per_fold']['base'][str(t)]['LED_AP50']} for t in range(5)], lambda d: d['x'])[0]:.3f} & {Lt['plain_640'][0]:.1f} & none \\\\",
            f"Plain 960 px & {msd([{'x': P['per_fold']['res960'][str(t)]['LED_AP50']} for t in range(5)], lambda d: d['x'])[0]:.3f} & {Lt['plain_960'][0]:.1f} & none \\\\"]
    for k in ('3', '5', '10', '20', '40'):
        rows.append(f"Cascade, $K={k}$ & {T[k]['mean_LED_AP50']:.3f} & {Lt['cascade_K'+k][0]:.1f} & {Lt['mean_crops_per_frame'][k]:.1f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_cost_body', "\n".join(rows))
    mac('numLatPlain', f"{Lt['plain_640'][0]:.1f}"); mac('numLatRes', f"{Lt['plain_960'][0]:.1f}"); mac('numLatCascForty', f"{Lt['cascade_K40'][0]:.1f}"); mac('numLatCascTen', f"{Lt['cascade_K10'][0]:.1f}")
    for k in ('3', '5', '10', '20', '40'):
        mac('numTopk' + {'3': 'Three', '5': 'Five', '10': 'Ten', '20': 'Twenty', '40': 'Forty'}[k], f"{T[k]['mean_LED_AP50']:.2f}")
else:
    write('tab_cost_body', "\\begin{tabular}{l}\\textit{pending}\\end{tabular}")

mac('numGflopsPlain', '6.3'); mac('numGflopsRes', '14.2'); mac('numGflopsCrop', '0.39')
if Lt:
    crops = Lt['mean_crops_per_frame']['10']
    mac('numCropsMean', f"{crops:.1f}"); mac('numGflopsCasc', f"{6.3 + 0.39 * crops:.1f}")
else:
    mac('numCropsMean', 'n/a'); mac('numGflopsCasc', 'n/a')

# ---------------------------------------------------------------- BDD cascade ---------------------------------------------
B = J('bdd_cascade.json')
if B:
    rows = ["\\begin{tabular}{lcccc}", "\\toprule", "System & Red & Green & Yellow & Mean \\\\", "\\midrule"]
    for k, lab in (('baseline', 'Plain 640 px detector'), ('cascade', 'Cascade')):
        rows.append(f"{lab} & " + " & ".join(f"{B[k][str(c)]['AP50']:.3f}" for c in (0, 1, 2)) + f" & \\textbf{{{B[k+'_mean_AP50']:.3f}}} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_bdd_body', "\n".join(rows))
    mac('numBddPlain', f2(B['baseline_mean_AP50'])); mac('numBddCasc', f2(B['cascade_mean_AP50']))
    BB = J('bdd_bootstrap.json')
    if BB:
        mac('numBddDiff', sg3m(BB['diff'])); mac('numBddDiffLo', sg3m(BB['diff_ci95'][0])); mac('numBddDiffHi', sg3m(BB['diff_ci95'][1]))
        pc = BB['per_class_diff_ci95']
        diffrow = "Difference, 95\\% interval & " + " & ".join(f"{pc[str(c)][0]:+.3f} to {pc[str(c)][1]:+.3f}" for c in (0, 1, 2)) + f" & {BB['diff']:+.3f} [{BB['diff_ci95'][0]:+.3f}, {BB['diff_ci95'][1]:+.3f}] \\\\"
        rows2 = rows[:-2] + ["\\midrule", diffrow, "\\bottomrule", "\\end{tabular}"]
        write('tab_bdd_body', "\n".join(rows2))
    mac('numBddAbstract', f"On the public BDD100K traffic-light test split the same cascade raises the mean AP@0.50 from {B['baseline_mean_AP50']:.2f} to {B['cascade_mean_AP50']:.2f}.")
else:
    write('tab_bdd_body', "\\begin{tabular}{l}\\textit{pending}\\end{tabular}")
    mac('numBddAbstract', '[BDD RESULT PENDING]'); mac('numBddPlain', 'n/a'); mac('numBddCasc', 'n/a'); mac('numBddDiff', 'n/a'); mac('numBddDiffLo', 'n/a'); mac('numBddDiffHi', 'n/a')

# ---------------------------------------------------------------- obstacle counts / misc ----------------------------------
z = 1.96
mac('numWilsonTwelve', f"{100*z*z/(12+z*z):.0f}")
mac('numWilsonTen', f"{100*z*z/(10+z*z):.0f}")
mac('numWilsonTwenty', f"{100*z*z/(20+z*z):.0f}")
rows = ["\\begin{tabular}{lcc}", "\\toprule", "Event & Without lane filter & With lane filter \\\\", "\\midrule",
        "Halt required (obstacle in lane) & \\pl{12} & \\pl{12} \\\\",
        "Correct halt & \\pl{12} & \\pl{12} \\\\",
        "Missed halt & \\pl{0} & \\pl{0} \\\\",
        "Pass required (obstacle off lane) & \\pl{12} & \\pl{12} \\\\",
        "Correct pass & \\pl{5} & \\pl{11} \\\\",
        "False halt & \\pl{7} & \\pl{1} \\\\",
        "\\bottomrule", "\\end{tabular}"]
write('tab_obstacle_counts_body', "\n".join(rows))

# ---------------------------------------------------------------- deployed rule (offline replica) ---------------------------------
DR = J('deployed_rule.json')
if DR:
    pc_ = lambda x: f"{100*x:.1f}"
    for tag, nm in (('v2base', 'Base'), ('v2bddinit', 'Bdd'), ('v2res960', 'Res'), ('v2cascade', 'Casc')):
        r_ = DR[tag]
        mac(f'numDrFg{nm}', pc_(r_['false_go_on_red'][0])); mac(f'numDrFgLo{nm}', pc_(r_['false_go_on_red'][1])); mac(f'numDrFgHi{nm}', pc_(r_['false_go_on_red'][2]))
        mac(f'numDrFs{nm}', pc_(r_['false_stop_on_green'][0])); mac(f'numDrFsLo{nm}', pc_(r_['false_stop_on_green'][1])); mac(f'numDrFsHi{nm}', pc_(r_['false_stop_on_green'][2]))
        mac(f'numDrFy{nm}', pc_(r_['false_go_on_yellow'][0]))
    rows = ["\\begin{tabular}{lccc}", "\\toprule", "System & False go, red (\\%) & False go, yellow (\\%) & False stop, green (\\%) \\\\", "\\midrule"]
    for tag, lab in (('v2base', 'Baseline'), ('v2bddinit', '+ BDD100K pretraining'), ('v2res960', '+ 960 pixel input'), ('v2cascade', 'Cascade')):
        r_ = DR[tag]
        cell = lambda x: f"{100*x[0]:.1f} [{100*x[1]:.1f}, {100*x[2]:.1f}]"
        rows.append(f"{lab} & {cell(r_['false_go_on_red'])} & {100*r_['false_go_on_yellow'][0]:.1f} & {cell(r_['false_stop_on_green'])} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write('tab_deployed_body', "\n".join(rows))
else:
    write('tab_deployed_body', "\\begin{tabular}{l}\\textit{pending}\\end{tabular}")

# ---------------------------------------------------------------- write numbers.tex ----------------------------------------
lines = ['% AUTO-GENERATED by code/build_numbers_tables.py - do not edit by hand']
for k, v in MAC.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
open(M + r"\numbers.tex", 'w', encoding='utf-8').write("\n".join(lines) + "\n")
print(len(MAC), 'macros;', len(glob.glob(M + r"\tables\*.tex")), 'tables')
