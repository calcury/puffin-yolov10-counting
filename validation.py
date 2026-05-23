from ultralytics import YOLO

MODEL_PATH = "runs/detect/train_stage_2/weights/best.pt"
DATA_YAML = "dataset/data.yaml"

# Hyperparameters
MY_CONF = 0.1  # Threshold
MY_NMS = 0.75   # NMS

model = YOLO(MODEL_PATH)

val_metrics = model.val(
    data=DATA_YAML,
    split="val",
    conf=MY_CONF,
    iou=MY_NMS,
    plots=True,
    name="val"
)

print("\nValidation Result")
print(f"mAP50:     {val_metrics.results_dict['metrics/mAP50(B)']:.4f}")
print(f"Precision: {val_metrics.results_dict['metrics/precision(B)']:.4f}")
print(f"Recall:    {val_metrics.results_dict['metrics/recall(B)']:.4f}")
print("-" * 50)

test_metrics = model.val(
    data=DATA_YAML,
    split="test",
    conf=MY_CONF,
    iou=MY_NMS,
    plots=True,
    name="test"
)

print("\nTest Result")
print(f"mAP50:     {test_metrics.results_dict['metrics/mAP50(B)']:.4f}")
print(f"mAP50-95:  {test_metrics.results_dict['metrics/mAP50-95(B)']:.4f}")
print(f"Precision: {test_metrics.results_dict['metrics/precision(B)']:.4f}")
print(f"Recall:    {test_metrics.results_dict['metrics/recall(B)']:.4f}")