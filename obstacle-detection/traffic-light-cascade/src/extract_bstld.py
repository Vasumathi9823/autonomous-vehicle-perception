"""Extract the Bosch Small Traffic Lights archives into their own empty folders (zipfile refuses path traversal).
The train and test archives use plain deflate.  The small 'additional' archive uses deflate64 and is extracted with the Windows tar."""
import zipfile, sys, os
R = "<PROJECT_ROOT>/Revision_2026/data/"
for z, d in [('dataset_test_rgb.zip', 'test')]:
    with zipfile.ZipFile(R + 'bstld_raw/' + z) as zf:
        for m in zf.infolist():
            if m.filename.startswith('/') or '..' in m.filename:
                raise SystemExit('unsafe path ' + m.filename)
        zf.extractall(R + 'bstld_ex/' + d)
    print('extracted', z, flush=True)
