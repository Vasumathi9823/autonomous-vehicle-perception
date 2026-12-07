"""Build VT_updated/Manuscript_VT_updated.tex from the submitted file (Downloads/main (2).tex).

Title, abstract and introduction are kept verbatim.  In Sections II to VI, removed text is struck out (\\sout), removed tables,
figures and equations are crossed out (\\crossout), and new or replaced results are highlighted in yellow (\\new, \\newblk, \\newmath).
New text is taken from the ITS manuscript sources (manuscript/src_its) so that both versions report the same numbers.
A summary of revisions with hyperlinks (VT_updated/revisions_vt.tex) is inserted after the references.
"""
import os, re, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_manuscript_its import match_brace, inline_numbers, process, wrap

R = r"<PROJECT_ROOT>\Revision_2026"
M = R + r"\manuscript"
V = R + r"\VT_updated"
ORIG_PATH = r"C:/Users/<USER>\Downloads\main (2).tex"
ORIG = open(ORIG_PATH, encoding='utf-8').read().split('\n')
for d in ('figures', 'tables'):
    os.makedirs(V + '\\' + d, exist_ok=True)
FAIL = []


def L(a, b):
    return ORIG[a - 1:b]


def nocomment(s):
    return re.sub(r'(?<!\\)%.*$', '', s)


# ------------------------------------------------------------------ strike helpers
def sout(t):
    t = '\n'.join(nocomment(x) for x in t.split('\n')).strip()
    return '\\sout{' + wrap(t) + '}' if t else ''


def x_env(env):
    """cross out a table or figure and strike its caption"""
    pos = 0
    while True:
        i = env.find('\\caption{', pos)
        if i < 0:
            break
        j = match_brace(env, i + 8)
        inner = '\n'.join(nocomment(x) for x in env[i + 9:j - 1].split('\n')).strip()
        rep = '\\caption{\\sout{' + inner + '}}'
        env = env[:i] + rep + env[j:]
        pos = i + len(rep)
    env = re.sub(r'(\\includegraphics(?:\[[^\]]*\])?\{[^}]*\})', lambda m: '\\crossout{' + m.group(1) + '}', env)
    a = env.find('\\begin{tabular}')
    if a >= 0:
        b = env.rfind('\\end{tabular}') + len('\\end{tabular}')
        env = env[:a] + '\\crossout{' + env[a:b] + '}' + env[b:]
    return env


def x_eq(env):
    m = re.match(r'\\begin\{equation\}(.*)\\end\{equation\}', env, re.S)
    body = m.group(1)
    labs = ''.join(re.findall(r'\\label\{[^}]*\}', body))
    body = re.sub(r'\\label\{[^}]*\}', '', body)
    body = '\n'.join(nocomment(x) for x in body.split('\n')).strip()
    return '\\begin{equation}\\crossout{$\\displaystyle ' + body + '$}' + labs + '\\end{equation}'


def strike_lines(lines):
    out, para, i = [], [], 0

    def flush():
        if para:
            t = '\n'.join(para).strip()
            if t:
                s = sout(t)
                if s:
                    out.append(s + '\n')
            para.clear()
    while i < len(lines):
        s = lines[i]
        st = s.strip()
        if st.startswith('%'):
            i += 1
            continue
        m = re.match(r'\\begin\{(equation|table\*?|figure\*?)\}', st)
        if m:
            flush()
            end = '\\end{' + m.group(1) + '}'
            j = i
            while end not in lines[j]:
                j += 1
            env = '\n'.join(lines[i:j + 1])
            out.append(x_eq(env) if m.group(1) == 'equation' else x_env(env))
            i = j + 1
            continue
        m = re.match(r'\\(subsubsection|subsection)\{(.*)\}\s*$', st)
        if m:
            flush()
            out.append('\\' + m.group(1) + '{\\strikehead{' + m.group(2) + '}}')
            i += 1
            continue
        if st.startswith('\\label{'):
            flush()
            i += 1
            continue
        if not st:
            flush()
            i += 1
            continue
        para.append(s)
        i += 1
    flush()
    return '\n'.join(out)


# ------------------------------------------------------------------ new (yellow) fragments from the ITS sources
def rd(name):
    return open(M + '\\src_its\\' + name, encoding='utf-8').read()


def unwrap(text, cmd):
    key = '\\' + cmd + '{'
    while True:
        i = text.find(key)
        if i < 0:
            return text
        j = match_brace(text, i + len(key) - 1)
        text = text[:i] + text[i + len(key):j - 1] + text[j:]


RENAME = (('tab:perclass', 'tab:nperclass'), ('tab:confidence_cal', 'tab:nconfidence'), ('tab:obstacle_shift', 'tab:nobstacle'),
          ('eq:in_lane', 'eq:nin_lane'), ('eq:clearance', 'eq:nclearance'), ('eq:decision', 'eq:ndecision'))
HEAD = re.compile(r'^\\(subsection|subsubsection)\{(.*)\}\s*$')
ENV = re.compile(r'\\begin\{(equation|table\*?|figure\*?)\}.*?\\end\{\1\}', re.S)


def hl_text(seg):
    out = []
    for p in re.split(r'\n\s*\n', seg):
        lines = p.split('\n')
        head, rest = [], []
        for ln in lines:
            s = ln.strip()
            if not rest and (s.startswith('%') or s.startswith('\\label') or not s):
                head.append(ln)
            elif not rest and HEAD.match(s):
                m = HEAD.match(s)
                head.append('\\' + m.group(1) + '{\\newhead{' + m.group(2) + '}}')
            else:
                rest.append(ln)
        if head and any(h.strip() for h in head):
            out.append('\n'.join(h for h in head if h.strip()))
        if rest:
            comments = [r for r in rest if r.strip().startswith('%')]
            body = '\n'.join(r for r in rest if not r.strip().startswith('%')).strip()
            tg = ''
            mm = re.match(r'^((?:\\tg\{[^}]*\})+)(.*)$', body, re.S)
            if mm:
                tg, body = mm.group(1), mm.group(2).strip()
            if body:
                out.append(tg + '\\new{' + body + '}')
            elif tg:
                out.append(tg)
            out.extend(comments)
    return '\n\n'.join(out)


def hl_env(env, kind):
    if kind == 'equation':
        labs = ''.join(re.findall(r'\\label\{[^}]*\}', env))
        body = re.sub(r'\\label\{[^}]*\}', '', env[len('\\begin{equation}'):-len('\\end{equation}')]).strip()
        if '\\\\' in body and '\\begin{cases}' not in body:
            body = '\\begin{aligned}' + body + '\\end{aligned}'
        return '\\begin{equation}\\newmath{' + body + '}' + labs + '\\end{equation}'
    i = env.find('\\caption{')
    if i >= 0:
        j = match_brace(env, i + 8)
        env = env[:i] + '\\caption{\\new{' + env[i + 9:j - 1] + '}}' + env[j:]
    env = re.sub(r'(\\fit(?:col|wide)\{\\input\{[^}]*\}\})', r'\\newblk{\1}', env)

    def img(m):
        opt = re.sub(r'width=\\columnwidth', r'width=\\dimexpr\\columnwidth-2\\fboxsep\\relax', m.group(1) or '')
        return '\\newblk{\\includegraphics' + opt + '{' + m.group(2) + '}}'
    env = re.sub(r'\\includegraphics(\[[^\]]*\])?\{([^}]*)\}', img, env)
    return env


def hl(text):
    """highlight a fragment: text -> \\new, equations -> \\newmath, tables and figures -> \\newblk, headings -> \\newhead"""
    for c in ('new', 'newblk', 'newmath'):
        text = unwrap(text, c)
    res, pos = [], 0
    for m in ENV.finditer(text):
        res.append(hl_text(text[pos:m.start()]))
        res.append(hl_env(m.group(0), m.group(1)))
        pos = m.end()
    res.append(hl_text(text[pos:]))
    t = '\n\n'.join(r for r in res if r.strip())
    for a, b in RENAME:
        t = t.replace(a, b)
    return t + '\n'


def between(t, a, b=None):
    i = t.index(a)
    j = t.index(b, i) if b else len(t)
    return t[i:j]


d30, d40, d50, d60 = rd('30_platform.tex'), rd('40_benchmark.tex'), rd('50_obstacle.tex'), rd('60_discussion.tex')

# ---- ITS pieces
dataset_new = between(d30, 'The recordings come from four projects.', '\\subsection{Pixel Size and Detection Loss Behaviour}')
lead31 = ("The testbed camera sits 12~cm above the floor and views signals from distances that differ from full scale geometry. "
          "Equation~(\\ref{eq:area}) therefore cannot establish the pixel sizes of the testbed. They are measured directly. ")
r31 = between(d30, '\\tg{R31}', '\\subsubsection{Localisation Loss}').replace('\\tg{R31}\\new{', '\\tg{R31}\\new{' + lead31, 1)
r25 = between(d30, '\\tg{R25}', '\\subsubsection{Distribution Focal Loss}')
dfl_new = ("Equation~(\\ref{eq:dfl_res}) predicts that a finer stride $R$ should help. "
           "Section~\\ref{sec:remedies} tests this prediction with a detection head at stride 4.")

metrics = between(d40, '\\subsection{Metrics and Training Protocol}', '\\subsection{Zero Shot Transfer}')
metrics = metrics.replace('\\subsection{Metrics and Training Protocol}', '\\subsubsection{Metrics and Training Protocol}')
audit_full = between(d40, '\\subsection{Annotation Audit and Leakage Free Evaluation}')
bi = audit_full.index('The frames carry no label of their lighting condition.')
bj = audit_full.index('\\subsection{Public Real World Check')
part1, brightness, part2 = audit_full[:bi], audit_full[bi:bj], audit_full[bj:]

lane = between(d50, '\\subsection{Lane Filter and Decision Logic}', '\\subsection{Closed Loop Obstacle Trials}')
lane = re.sub(r'\\subsection\{Lane Filter and Decision Logic\}\s*\\label\{sec:lanefilter\}', lambda m: '\\label{sec:lanefilter}', lane)
rule = between(d50, 'The traffic light module acts on the detections as follows.', 'The delay from detection to actuation is 42')
rule = rule.replace('The traffic light module acts on the detections as follows.',
                    'The frame of the ZED mini left camera is resized to $640\\times640$ pixels and passed to the TensorRT engine.', 1)
rule = rule.replace('\\mathrm{STOP} & \\text{if a red light, a yellow light or a stop sign is kept},\\\\',
                    '\\mathrm{STOP} & \\text{if a red light, a yellow light}\\\\ & \\text{or a stop sign is kept},\\\\')
lane = lane.replace('\\mathbb{1}', '\\mathbf{1}')
decision = between(d50, '\\subsection{Decision Level Analysis}')
# the two rates do not fit on one line in a single column
decision = decision.replace(',\\qquad\n  \\mathrm{FS}=', ',\\\\\n  \\mathrm{FS}=').replace('\\mathrm{FG}=', '\\mathrm{FG}&=').replace('\\mathrm{FS}=', '\\mathrm{FS}&=')

disc_data = between(d60, 'The strongest result of this study', '\\subsection{Spatial Reasoning')
r24 = between(d60, '\\tg{R24}', 'The dataset covers 1,516 frames')
limits = between(d60, 'Five folds over 156 groups', '\\tg{R12}')
loop_lim = ("The closed loop trials are few and were recorded with an earlier detector. "
            "The corrected detectors need a new trial series with logged events.")
concl = between(d60, '\\subsection{Conclusions}', '\\section*{Acknowledgment}')
concl_A = ("The central result of this study is that the data, not the detector, limited the first experiments. "
           "A shifted class index and a random split of near duplicate frames changed which results could be trusted. "
           "Their correction raised the LED AP of a baseline detector from \\numLedV{} to \\numLedW{} on the same test labels. "
           "It also removed an optimistic bias of about \\numLeakGap{} from the evaluation. "
           "Teams that merge annotation exports or split video frames at random should check both points before they compare architectures.")
concl_B = between(concl, 'With the data corrected', 'Average precision does not answer')
concl_B = concl_B.rstrip() + ("\n\nThe zero shot benchmark showed that no public source transfers the LED states without adaptation. "
                              "The box size divergence ordered the sources, but four sources do not support a general rule for source selection.")
concl_D = between(concl, 'Average precision does not answer', 'On the vehicle, the pipeline')

# ------------------------------------------------------------------ builder state
out = []


def keep(a, b):
    out.append('\n'.join(L(a, b)))


def strike(a, b):
    out.append(strike_lines(L(a, b)))


def add(t):
    out.append(t)


def edit(a, b, subs=(), raw=()):
    """keep lines a..b; each (old, new) in subs is struck and followed by yellow new text; raw replacements are silent"""
    t = '\n'.join(L(a, b))
    for old, new in subs:
        if old not in t:
            FAIL.append((a, b, old[:70]))
            continue
        tags = ''
        mm = re.match(r'^((?:\\tg\{[^}]*\})+)', new)
        if mm:
            tags, new = mm.group(1), new[len(mm.group(1)):]
        t = t.replace(old, tags + sout(old) + ('\\new{' + new + '}' if new else ''), 1)
    for old, new in raw:
        if old not in t:
            FAIL.append((a, b, 'RAW ' + old[:70]))
            continue
        t = t.replace(old, new)
    out.append(t)


# ------------------------------------------------------------------ preamble
pre_txt = '\n'.join(L(1, 50))
extra = r"""
\usepackage{soul}
\usepackage[normalem]{ulem}
\usepackage{tikz}
\usepackage{adjustbox}
\usepackage{longtable}
\usepackage[hidelinks]{hyperref}
\definecolor{editYellow}{RGB}{255,255,0}
\sethlcolor{editYellow}
\newcommand{\new}[1]{\hl{#1}}
\newcommand{\newblk}[1]{\colorbox{editYellow}{#1}}
\newcommand{\newmath}[1]{\colorbox{editYellow}{$\displaystyle #1$}}
\DeclareRobustCommand{\newhead}[1]{\texorpdfstring{\colorbox{editYellow}{#1}}{#1}}
\DeclareRobustCommand{\strikehead}[1]{\texorpdfstring{\sout{#1}}{#1}}
\newcommand{\fitcol}[1]{\adjustbox{max width=\dimexpr\columnwidth-2\fboxsep\relax}{#1}}
\newcommand{\fitwide}[1]{\adjustbox{max width=\dimexpr\textwidth-2\fboxsep\relax}{#1}}
\newcommand{\crossout}[1]{\begin{tikzpicture}[baseline=(xn.base)]\node[inner sep=0pt](xn){#1};\draw[red,line width=0.8pt](xn.north west)--(xn.south east);\draw[red,line width=0.8pt](xn.north east)--(xn.south west);\end{tikzpicture}}
\newcommand{\tg}[1]{\hypertarget{rv:#1}{}}
\newcommand{\goto}[2]{\textcolor{blue!60!black}{\hyperlink{rv:#1}{#2}}}
\newcommand{\pl}[1]{\textcolor{blue}{#1}}
"""
pre_txt = pre_txt.replace('\\usepackage{siunitx}', '\\usepackage{siunitx}' + extra, 1)
pre_txt = re.sub(r'\\graphicspath\{.*?\n\}', lambda m: '\\graphicspath{{figures/}}', pre_txt, flags=re.S)
add(pre_txt)

# ---- front matter: title, abstract, introduction (verbatim)
keep(51, 126)

# ---- Section II
keep(127, 135)
edit(136, 136, [("None of these standard methods was designed for this regime, and this paper provides experimental validation of why standard detection losses fail under it.",
                 "Section~\\ref{sec:benchmark} tests which remedies help for traffic light states of about ten pixels.")])
keep(137, 137)
edit(138, 138, [("Multi-architecture comparisons confirm that no single architecture dominates across domain shifts~\\cite{alimov2024roadalmaty}.",
                 "A comparison of three detectors on a regional road dataset reports large differences between architectures under domain shift~\\cite{alimov2024roadalmaty}.")])
keep(139, 139)
edit(140, 140, [("Theoretical analysis shows that attention weights concentrate on statistically dominant gradient signals rather than semantically relevant regions~\\cite{abbasi2023attention,zhang2021attention}, and when annotations are inconsistent, attention mechanisms can reinforce incorrect signals rather than correct them.", ""),
                ("Evidence for this in computer vision has been largely qualitative or restricted to image classification; this paper provides a quantitative test in AV object detection, where a 30-second automated annotation correction raises mAP by 234 percent while three architectural modifications produce no net improvement.",
                 "Label errors can change the ranking of detectors~\\cite{northcutt2021confident}. Section~\\ref{sec:benchmark} quantifies such data effects for traffic light detection. Label provenance and the evaluation protocol change both the absolute and the relative results.")])
keep(141, 143)
edit(144, 144, [("Applying HSV priors at inference further improves state discrimination under illumination changes~\\cite{shen2019traffic}, and feature alignment during fine-tuning is the primary performance factor for edge platforms with limited target-domain data~\\cite{libao2025lightweight}.", ""),
                ("All of these methods assume traffic-light heads occupying tens to hundreds of pixels; the sub-16-pixel regime arising from physical scaling at a factor of 0.1 has not been studied.",
                 "Many of these methods use lights that cover tens to hundreds of pixels. Small lights are common in public data, since the median size in BDD100K is \\numBddMedian{} pixels at a detector input of 640 pixels.")])
keep(145, 148)

# ---- Section III
keep(149, 157)
edit(158, 158, [(", providing $1920\\times1080$ red-green-blue-depth (RGBD) images at up to 60 frames per second (fps).",
                 ". In the deployed configuration it delivers images of $1280\\times720$ pixels at up to 60 frames per second (fps). The dataset frames were recorded at $1920\\times1080$ pixels and 30~fps.")])
keep(159, 161)
edit(162, 162, [("letterboxes the frame to $640\\!\\times\\!640$", "resizes the frame directly to $640\\!\\times\\!640$ pixels"),
                ("a lane-segmentation node that fits two lane-boundary polynomials from the HSV-thresholded bottom half of the frame.",
                 "a lane segmentation node that fits a pair of hyperbolic curves to the green and the blue lane tapes."),
                ("A hazard-scoring node fuses traffic detections into a scalar score $H(t)$ and issues stop or go commands through a dead-band threshold (Section~\\ref{sec:embedded});",
                 "A decision module, drawn as Hazard Scorer in Fig.~\\ref{fig:architecture}, converts traffic light detections into stop or go commands with class specific confidence thresholds (Section~\\ref{sec:embedded}),")])
keep(163, 173)
edit(174, 174, [("Images at $1280\\times720$", "Frames"),
                ("Dataset splits: 1,937 train / 554 val / 277 test; 5,471 total instances across all classes.", "")])
add(hl(dataset_new))
keep(175, 194)
add(hl(r31))
keep(195, 212)
add(hl(r25))
keep(213, 227)
add('\\new{' + dfl_new + '}')
keep(228, 229)
edit(230, 232, [("With imbalanced classes and noisy child-parent annotations, the frequency-weighted gradient update suppresses LED-state recall in\nfavour of structural majority classes.",
                 "The corrected dataset has fewer instances of each LED state than of the housing class (Table~\\ref{tab:classcounts}), so frequent classes may dominate the gradient. No experiment of this paper isolates the effect, and it remains a hypothesis.")])
keep(233, 240)

# ---- Section IV
keep(251, 251)
add('\\section{Transfer Benchmarking and \\strikehead{Data-Centric Repair}\\newhead{Annotation Audit and Remedies}}')
keep(253, 257)
edit(258, 269, [(", and then fine-tuned (FT) for 50 epochs on \\deftname{}\ntraining split.\nThis yields 16 ZS evaluations and 16 FT evaluations.",
                 ". This yields 16 ZS evaluations."),
                ("Fine-tuning uses LR$_0 = 0.001$ from the source checkpoint.", "")])
keep(270, 293)
add(hl("The zero shot evaluation uses all 1,516 frames of \\deftname{}2, because a zero shot model never sees the target data. "
       "Training on \\deftname{}2 is studied under the source grouped protocol of Section~\\ref{sec:deft}.\n\n" + metrics))
keep(294, 294)
add('\\label{sec:zeroshot}')
keep(295, 295)
edit(296, 308, [("Table~\\ref{tab:transfer} reports all 16 ZS configurations;\nFigs.~\\ref{fig:heatmap} and~\\ref{fig:transfer_bar} visualise the\nsame results as a heatmap and grouped bar chart respectively.",
                 "Table~\\ref{tab:zs} reports all 16 ZS configurations on the corrected frames of \\deftname{}2."),
                ("below 0.08 despite", "at most \\numZsMax{} despite"), ("0.007--0.076", "below 0.09")])
strike(309, 345)
add(hl(r"""
\begin{table}[t]
\centering
\caption{Zero shot mAP@0.50 over ten classes on the 1,516 frames of \deftname{}2.}
\label{tab:zs}
\renewcommand{\arraystretch}{1.12}
\small
\fitcol{\input{tables/tab_zs_body}}
\end{table}

The LED AP of every zero shot model is at most \numZsLed.
"""))
strike(346, 353)
keep(354, 365)
strike(366, 381)
add(hl(r"""
\tg{R33}The mean zero shot mAP@0.50 of the four architectures is \numZsMeanBdd{} for BDD100K, \numZsMeanGtsdb{} for GTSDB+STL, \numZsMeanIdd{} for IDD and \numZsMeanBfmc{} for BFMC. Divergence and accuracy are ordered alike. Their Spearman rank correlation is \numRhoJsdZs. The number of shared classes (4, 7, 3 and 6) is unrelated to the accuracy rank (correlation \numRhoCovZs). Four sources give little statistical power, since even a perfect rank correlation has an exact two sided $p$ value of 0.083. The zero shot scores are small and are dominated by the car class. The benchmark therefore supports no general rule for source selection. Fig.~\ref{fig:jsd} shows the divergences. Section~\ref{sec:remedies} shows that pretraining on traffic light data of matching size helps clearly.
"""))
edit(382, 390, raw=[('\\includegraphics[width=\\textwidth,height=8cm]{Fig_area_distribution_jsd.png}',
                     '\\newblk{\\includegraphics[width=0.97\\textwidth]{Fig_area_distribution_jsd_vt.png}}')])
edit(391, 405, [("achieves 0.924~mAP@0.50, the highest in the benchmark,", "is the largest model of the benchmark"),
                ("YOLOv8n is Pareto-optimal at 11.8\\,ms inference and 0.892~mAP@0.50\nfrom GTSDB+STL, as illustrated in Fig.~\\ref{fig:pareto}.",
                 "YOLOv8n is the fastest of the deployable models at 11.8\\,ms inference."),
                ("YOLOv11n was used for the repair pipeline because the architecture\nbenchmark was not yet complete at pipeline design time; the deployed\nsystem uses the same model, and the rationale is discussed further\nin Section~\\ref{sec:embedded}.",
                 "YOLOv11n was used for the experiments of this paper, and the deployed system uses the same model (Section~\\ref{sec:embedded}).")])
strike(406, 415)
add('\\subsection{\\strikehead{Annotation Diagnosis and Repair}}')
strike(419, 644)
add(hl(part1))
keep(646, 648)
strike(649, 713)
add(hl(brightness))
add(hl(part2))

# ---- Section V
keep(714, 733)
strike(734, 738)
add(hl(r"""
BDD100K contains the car class and therefore supervises vehicle detection at full scale. The four benchmark architectures trained on BDD100K were evaluated on all 1,516 frames of \deftname{}2. Of these, 394 contain the QCar. YOLOv11n was then trained on \deftname{}2 with the protocol of Section~\ref{sec:metrics}.
% TODO (author): confirm which obstacle detector produced the closed loop trials (colour contour method, COCO YOLOv5s, or the detector of this paper) and state it here.
"""))
edit(739, 752, raw=[('Table~\\ref{tab:obstacle_shift} quantifies', 'Table~\\ref{tab:nobstacle} quantifies')])
strike(753, 778)
add(hl(r"""
\begin{table}[t]
\centering
\caption{Car AP@0.50 on \deftname{}2. Zero shot results are for BDD100K trained detectors of the four architectures. The last row is the mean and standard deviation over five folds.}
\label{tab:obstacle_shift}
\footnotesize
\renewcommand{\arraystretch}{1.12}
\fitcol{\input{tables/tab_obstacle_body}}
\end{table}

The zero shot car AP lies between \numCarZsLo{} and \numCarZsHi{} for the four architectures. The QCar is partly recognised, but not reliably. After training on \deftname{}2, the car class reaches \numCarFT, the easiest class of the dataset.
"""))
keep(779, 781)
strike(782, 840)
add(hl(lane))
edit(853, 882, [(" Traffic signal control results from a separate 10-run evaluation are reported in Table~\\ref{tab:control}.", "")])
add(hl(r"""
\tg{R34}Table~\ref{tab:obstacle_counts} lists the event counts of the 12 obstacle trials. Twelve trials bound a rare error only loosely. If no event occurs in $n$ independent events, the upper end of the 95 percent Wilson interval of Eq.~(\ref{eq:wilson}) simplifies to
\begin{equation}
  p_{\mathrm{upper}}=\frac{z^2}{n+z^2},\qquad z=1.96 .
  \label{eq:zero}
\end{equation}
For $n=12$ this equals \numWilsonTwelve{} percent. The absence of a missed halt in the trials therefore does not guarantee a low rate. A larger series is required for a safety claim.
% TODO (author): replace every blue value in Table obstacle_counts by the counts from the trial logs (sensors_*.csv and frontcam_*.svo on the Jetson), then recompute the rates of Table obstacle_control.
\begin{table}[t]
\centering
\caption{Event counts of the 12 obstacle trials.}
\label{tab:obstacle_counts}
\footnotesize
\renewcommand{\arraystretch}{1.12}
\fitcol{\input{tables/tab_obstacle_counts_body}}
\end{table}
"""))
keep(883, 885)
edit(886, 896, [("(GTSDB+STL source, Stage~1 repair)", "(trained on the corrected labels)"),
                ("YOLOv11n was selected at repair-pipeline design time, before the Pareto\nbenchmark was complete; the 0.005 mAP difference from Pareto-optimal\nYOLOv8n is within measurement noise and does not affect any reported\nconclusion (see Section~\\ref{sec:benchmark} for architecture selection\nrationale).",
                 "YOLOv11n was used for the experiments of this paper. YOLOv8n is the fastest deployable model. The accuracy difference between both models was not measured again under the grouped protocol.")])
keep(897, 920)
strike(921, 925)
add(hl(r"""
Zero shot mAP@0.50 is at most \numZsMax{} for every source and architecture. Training on \deftname{}2 reaches \numMapW{} for the baseline and \numMapAllCasc{} for the cascade of Section~\ref{sec:remedies}.
"""))
keep(926, 938)
strike(939, 942)
add(hl("The decision level analysis of Section~\\ref{sec:decision} quantifies it on the test frames.\n"))
keep(943, 949)
strike(950, 984)
add(hl(rule))
keep(985, 994)
add(hl(decision))

# ---- Section VI
keep(995, 1003)
add('\\subsection{\\strikehead{Data Quality and Transfer Criterion}\\newhead{Data Quality and Transfer}}')
strike(1006, 1035)
add(hl(disc_data))
edit(1036, 1057, [("reduces false HALT commands without compromising safety, because the\nlane filter rejects irrelevant detections while the geometric clearance\ntest retains conservative behavior when passage is unsafe.",
                   "reduces false HALT commands. The lane filter rejects irrelevant detections, and the geometric clearance test keeps the halt when passage is unsafe. The number of trials is too small to bound the rate of missed halts tightly (Section~\\ref{sec:obstacle}).")],
     raw=[('Eqs.~\\ref{eq:in_lane}--\\ref{eq:decision}', 'Eqs.~\\ref{eq:nin_lane}--\\ref{eq:ndecision}')])
strike(1058, 1088)
add(hl(r24))
edit(1109, 1119, [("The three principles above were derived from experiments", "The findings above were obtained from experiments"),
                  ("The annotation repair experiment required running the full\ntrain-evaluate cycle several hundred times to characterise the\nmarginal contribution of each stage.\nThis was feasible in a few GPU-days on the small DEFT dataset but\nwould be prohibitively expensive on a full-scale one.",
                   "The comparisons of this paper required several dozen training runs. This was feasible on the small DEFT dataset but would be expensive on a full scale one."),
                  ("Characterising which background features the model was responding to\nvia GradCAM was possible because", "Analysing the errors of the detector was possible because")])
keep(1120, 1131)
edit(1132, 1153, [("2,768 images", "1,516 unique frames"),
                  ("clearance margin, and hazard\nweights", "clearance margin, and the class thresholds")])
add(hl(limits.rstrip() + "\n\n" + loop_lim + "\n"))
edit(1154, 1159, [("The HSV-based lane segmentation is brittle when painted markings shift\ntoward grey under low-lux or overexposed conditions.",
                   "\\tg{R12}The lane node relies on colour masks of two coloured tapes. This suits the controlled testbed, but it is brittle under strong changes of illumination or tape colour. Lane perception is not a contribution of this paper beyond its use in the obstacle filter.")])
keep(1160, 1167)
edit(1168, 1174, [("annotation repair script\n($\\mathcal{T}_{\\mathrm{lbl}}$), benchmark evaluation code",
                   "the corrected annotations, the label provenance mapping, the audit and evaluation code and the cascade implementation"),
                  ("(reproduced in Table~\\ref{tab:transfer})", "(reproduced in Table~\\ref{tab:zs})")])
keep(1175, 1179)
strike(1180, 1196)
add(hl(concl_A + "\n\n" + concl_B))
edit(1197, 1200, [("without introducing any missed hazards, and this integration\nrequirement scales directly to full-scale AV operation.",
                   "with no missed halt in 12 trials. These trials bound the rate of missed halts only loosely (Section~\\ref{sec:obstacle}). The integration requirement applies to full scale vehicles as well.")])
add(hl(concl_D))
keep(1201, 1224)

# ------------------------------------------------------------------ bibliography
its_bib_txt = rd('90_bib.tex')


def its_bib(key):
    m = re.search(r'\\bibitem\{' + re.escape(key) + r'\}\s*\n(.*?)(?=\n\s*\n|\\end\{thebibliography\})', its_bib_txt, re.S)
    return re.sub(r'\s+', ' ', m.group(1).strip()) if m else None


REPL = {'zou2018unsupervised': 'zou2018unsupervised', 'zhu2019scrdet': 'zhu2019scrdet', 'alimov2024roadalmaty': 'alimov2024roadalmaty',
        'de2016traffic': 'de2016traffic', 'srinivasa2019bfmc': 'bfmc2024site', 'xu2025smallscale': 'mokhtarian2024survey',
        'stager2024smallscale': 'li2025smallcars'}
STRUCK = ('abbasi2023attention', 'zhang2021attention', 'shen2019traffic', 'libao2025lightweight')
bib_items = re.split(r'\n(?=\\bibitem\{)', '\n'.join(L(1225, 1511)))
vt_keys, res = set(), []
for it in bib_items:
    m = re.match(r'\\bibitem\{([^}]*)\}\s*(.*)', it, re.S)
    if not m:
        res.append(it)
        continue
    key, body = m.group(1), re.sub(r'\s+', ' ', m.group(2).strip())
    vt_keys.add(key)
    if key in REPL:
        new = its_bib(REPL[key])
        if new is None:
            FAIL.append(('bib', key))
            res.append(it)
        else:
            res.append('\\bibitem{%s}\n\\sout{%s}\n\\new{%s}\n' % (key, nocomment(body), new))
    elif key in STRUCK:
        res.append('\\bibitem{%s}\n\\sout{%s}\n' % (key, nocomment(body)))
    else:
        res.append(it.rstrip() + '\n')
main_txt = '\n'.join(out)
cited = set()
for g in re.findall(r'\\cite\{([^}]*)\}', main_txt):
    cited.update(k.strip() for k in g.split(','))
cited = {('srinivasa2019bfmc' if k == 'bfmc2024site' else k) for k in cited}
added = []
for k in sorted(cited - vt_keys):
    b = its_bib(k)
    if b is None:
        FAIL.append(('missing bib', k))
        continue
    added.append('\\bibitem{%s}\n\\new{%s}\n' % (k, b))
bib_txt = '\n'.join(res) + '\n' + '\n'.join(added) + '\n\\end{thebibliography}\n'
out.append(bib_txt)
out.append(open(V + r"\revisions_vt.tex", encoding='utf-8').read())
out.append('\n\\end{document}\n')

final = '\n'.join(out)
final = final.replace('bfmc2024site', 'srinivasa2019bfmc')
final = inline_numbers(final)
final = process(final)
open(V + r"\Manuscript_VT_updated.tex", 'w', encoding='utf-8').write(final)

# ------------------------------------------------------------------ supporting files
for t in os.listdir(M + r"\tables"):
    if os.path.isfile(M + r"\tables\\" + t):
        shutil.copy(M + r"\tables\\" + t, V + r"\tables\\" + t)
for f in ('fig_size_distribution_v2.png', 'fig_cascade_pipeline.pdf', 'fig_remedies.pdf', '_audit_pedx_as_red.jpg', 'fig_system_architecture.png'):
    shutil.copy(M + r"\figures\\" + f, V + r"\figures\\" + f)
ROOT = r"<PROJECT_ROOT>"
for src in (r"\runs_comparison\detect\benchmark_v2\figures\Fig_4x4_heatmap.png", r"\runs_comparison\detect\benchmark_v2\figures\Fig_transfer_grouped_bar.png",
            r"\runs_comparison\detect\benchmark_v2\figures\Fig_speed_accuracy_pareto.png", r"\runs_comparison\detect\benchmark_v2\figures\Fig_repair_ablation.png",
            r"\diagnostics\exp2_gradcam.png", r"\diagnostics\exp3_hue_histograms.png", r"\diagnostics\fix2_augmentation_preview.png"):
    shutil.copy(ROOT + src, V + r"\figures\\" + os.path.basename(src))
print('written', len(final), 'chars; substitution failures:', FAIL)
