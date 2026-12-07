import os
from roboflow import Roboflow
from ultralytics import YOLO, settings
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import glob

# --- 1. LOCAL CONFIGURATION ---
rf = Roboflow(api_key=__import__("os").environ["ROBOFLOW_API_KEY"])
# Update this path to where your custom dataset is stored
custom_dataset_root = r"<PROJECT_ROOT>\DEFT_OD_Dataset_05_03"
custom_yaml = os.path.join(custom_dataset_root, "data.yaml")

# Configure Ultralytics to use your research folder
settings.update({
    'datasets_dir': r"<PROJECT_ROOT>",
    'runs_dir': r"<PROJECT_ROOT>\runs_comparison",
})

# --- 2. DOWNLOAD INTERNET DATASETS ---
datasets = {
    "KITTI": ("sebastian-krauss", "kitti-9amcz", 3),
    "Bosch_Full": ("yolov11-lxz2i", "traffic-light-dkggs-m44kd-vjsov-barcb-ordq1", 1),
    "Bosch_Scaled": ("sovitopencvuniversity", "small-traffic-light", 1),
    "GTSDB": ("yolo-gtsdb", "gtsdb-german-traffic-sign-detection-benchmark-iunjd", 1)
}

downloaded_paths = {}
for name, (ws, proj, ver) in datasets.items():
    print(f"Downloading {name}...")
    downloaded_paths[name] = rf.workspace(ws).project(proj).version(ver).download("yolov11").location

# --- 3. TRAIN 4 MODELS (Local Training) ---
# Note: For high accuracy, use 30-50 epochs. We use 10 for a quick score baseline.
model_weights = {}
for name, path in downloaded_paths.items():
    print(f"\n--- Training Model: {name} ---")
    model = YOLO("yolo11n.pt")
    results = model.train(
        data=os.path.join(path, "data.yaml"),
        epochs=10, 
        imgsz=640, 
        batch=16, 
        name=f"model_{name}"
    )
    model_weights[name] = os.path.join(results.save_dir, 'weights', 'best.pt')

# --- 4. CROSS-EVALUATION ON YOUR CUSTOM DATA ---
print("\n--- EVALUATING INTERNET MODELS ON CUSTOM DEFT TEST SET ---")
comparison_results = []

for name, weight_path in model_weights.items():
    model = YOLO(weight_path)
    # Validate against YOUR test set
    val_res = model.val(data=custom_yaml, split='test', verbose=False)
    
    comparison_results.append({
        "Model Name": name,
        "mAP50": val_res.results_dict.get('metrics/mAP50(B)', 0),
        "Precision": val_res.results_dict.get('metrics/precision(B)', 0),
        "Recall": val_res.results_dict.get('metrics/recall(B)', 0)
    })

# Add your baseline (from notebook)
comparison_results.append({"Model Name": "DEFT (Your Custom)", "mAP50": 0.845, "Precision": 0.791, "Recall": 0.822})

df_metrics = pd.DataFrame(comparison_results)
df_metrics.to_csv("internet_vs_custom_metrics.csv", index=False)
print("\n=== FINAL METRIC COMPARISON ===")
print(df_metrics.to_markdown(index=False))