"""Download the DEFT dataset from the GitHub release of this repository and unpack it.

usage:  python scripts/get_deft.py [--which fixed|original] [--out data/DEFT]

fixed     DEFT_OD_Dataset_Fixed.zip   final training ready set after annotation repair (default)
original  DEFT_OD_Dataset_05_03.zip   earlier annotations of 5 March, to reproduce the annotation repair experiment
"""
import argparse, os, sys, urllib.request, zipfile

REPO = 'Vasumathi9823/autonomous-vehicle-perception'          # replaced by the publishing step
TAG = 'deft-v1'
FILES = {'fixed': 'DEFT_OD_Dataset_Fixed.zip', 'original': 'DEFT_OD_Dataset_05_03.zip'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=FILES, default='fixed')
    ap.add_argument('--out', default=os.path.join('data', 'DEFT'))
    a = ap.parse_args()
    name = FILES[a.which]
    url = f'https://github.com/{REPO}/releases/download/{TAG}/{name}'
    os.makedirs(a.out, exist_ok=True)
    zpath = os.path.join(a.out, name)
    print('downloading', url)
    urllib.request.urlretrieve(url, zpath, reporthook=lambda b, bs, t: print(f'\r{b * bs / 1e6:7.1f} / {t / 1e6:.1f} MB', end='', file=sys.stderr))
    print()
    with zipfile.ZipFile(zpath) as z:
        z.extractall(a.out)          # the archive holds relative paths only
    os.remove(zpath)
    print('unpacked to', a.out)


if __name__ == '__main__':
    main()
