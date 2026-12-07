"""Make a corrected copy of the submitted Fig_area_distribution_jsd.png for the VT version.
The legend entry TT100K is renamed to GTSDB+STL (the name used in the paper) and the plot title, which states a conclusion that the
revised paper does not support, is removed.  The curves are not changed.  The original file is not modified."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib, os

SRC = r"<PROJECT_ROOT>\Revision_2026\manuscript\figures\Fig_area_distribution_jsd.png"
DST = r"<PROJECT_ROOT>\Revision_2026\VT_updated\figures\Fig_area_distribution_jsd_vt.png"
os.makedirs(os.path.dirname(DST), exist_ok=True)
im = Image.open(SRC).convert('RGB')
a = np.array(im).astype(int)
H, W = a.shape[:2]
# locate the legend frame (gray 214) on the right
fx0, fx1 = 1056, 1311
col = a[:, fx1]
ys = np.where((abs(col - 214).sum(axis=1) < 12))[0]
fy0, fy1 = ys.min(), ys.max()
# locate the swatch of the last entry (orange line left of the text)
sw = a[fy0 + 4:fy1 - 2, 1062:1100]
orange = (abs(sw[:, :, 0] - 245) < 25) & (abs(sw[:, :, 1] - 158) < 35) & (sw[:, :, 2] < 90)
oy = np.where(orange.any(axis=1))[0] + fy0 + 4
cy = int(oy.mean())
print('frame', fx0, fx1, fy0, fy1, 'last entry y', cy)
# text bounding box of the last entry
reg = a[cy - 12:cy + 12, 1104:fx1 - 2]
dark = (reg.sum(axis=2) < 450)
xs = np.where(dark.any(axis=0))[0]
tx0, tx1 = 1104 + xs.min(), 1104 + xs.max()
print('text x', tx0, tx1)
# erase old text
ImageDraw.Draw(im).rectangle([1102, cy - 13, fx1 - 2, cy + 13], fill=(255, 255, 255))
# calibrate the font to the width of the old label
font_path = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', 'DejaVuSans.ttf')
old_w = tx1 - tx0 + 1
best = None
for size in range(12, 30):
    f = ImageFont.truetype(font_path, size)
    w = f.getlength('TT100K (D_JS=0.078)')
    if best is None or abs(w - old_w) < abs(best[1] - old_w):
        best = (size, w)
size = best[0] + 1
print('font size', size)
font = ImageFont.truetype(font_path, size)
new = 'GTSDB+STL (D_JS=0.078)'
nw = int(font.getlength(new))
extra = max(0, (tx0 + nw + 10) - fx1)
# widen the canvas to the right so the legend frame can grow
canvas = Image.new('RGB', (W + extra, H), (255, 255, 255))
canvas.paste(im, (0, 0))
d = ImageDraw.Draw(canvas)
if extra:
    d.rectangle([fx1 - 3, fy0 + 2, fx1 + 4, fy1 - 2], fill=(255, 255, 255))
    d.line([(fx1 - 4, fy0), (fx1 + extra, fy0)], fill=(214, 214, 214), width=1)
    d.line([(fx1 - 4, fy1), (fx1 + extra, fy1)], fill=(214, 214, 214), width=1)
    d.line([(fx1 + extra, fy0), (fx1 + extra, fy1)], fill=(214, 214, 214), width=1)
bbox = font.getbbox('TT100K (D_JS=0.078)')
d.text((tx0, cy - (bbox[1] + bbox[3]) // 2), new, font=font, fill=(0, 0, 0))
# remove the title
top = 70
canvas = canvas.crop((0, top, canvas.size[0], H))
canvas.save(DST)
print('saved', DST, canvas.size)
