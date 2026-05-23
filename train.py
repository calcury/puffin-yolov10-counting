import torch
from ultralytics import YOLO

model = YOLO("yolov10n.pt")

# Freeze + Unfreeze
mode = [True, True]

if mode[0]:
    # Freeze the convolution layer
    for name, param in model.model.named_parameters():
        if "cv" in name and not any(head_key in name for head_key in ["cv4", "cv5", "io"]): 
            param.requires_grad = False
        elif isinstance(param, torch.nn.Conv2d) and param.kernel_size == (3, 3):
            param.requires_grad = False
        else:
            param.requires_grad = True

    model.to("cpu")
    model.train(
        data="dataset/data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        freeze=None,
        lr0=0.0005,
        lrf=0.01,
        name="train_stage_1"  # save temp
    )

if mode[1]:
    model_stage2 = YOLO("runs/detect/train_stage_1/weights/best.pt")

    FREEZE_UNTIL_LAYER = 10 

    frozen_count = 0
    trainable_count = 0

    for name, param in model_stage2.model.named_parameters():
        if name.startswith("model."):
            try:
                layer_num = int(name.split(".")[1])
                
                if layer_num < FREEZE_UNTIL_LAYER:
                    if "cv" in name or ".conv." in name:
                        param.requires_grad = False
                        frozen_count += 1
                        continue
            except (ValueError, IndexError):
                pass
        
        param.requires_grad = True
        trainable_count += 1

    model_stage2.to("cpu")
    model_stage2.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        freeze=None,
        
        lr0=0.0001,            
        lrf=0.01,
        name="train_stage_2"
    )