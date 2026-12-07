#!/bin/bash
# Bosch Small Traffic Lights Dataset (non-commercial research licence), Zenodo record 12706046. Resumable.
cd "<PROJECT_ROOT>/Revision_2026/data/bstld_raw"
B=https://zenodo.org/records/12706046/files
for f in non-commercial_license.pdf dataset_train_rgb.zip dataset_additional_rgb.zip dataset_test_rgb.zip; do
  curl -L -C - --retry 5 --retry-delay 10 -o "$f" "$B/$f?download=1" && echo "done $f"
done
md5sum *.zip non-commercial_license.pdf > md5_local.txt
echo ALLDONE
