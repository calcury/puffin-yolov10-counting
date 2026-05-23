import os
import cv2
from pathlib import Path

# 定义你要检查的数据集根目录
DATASET_DIR = r".\dataset"

def check_split(split_name):
    print(f"\n======== Checking: {split_name} ========")
    
    img_dir = os.path.join(DATASET_DIR, split_name, "images")
    lbl_dir = os.path.join(DATASET_DIR, split_name, "labels")

    valid_extensions = {".png"}
    
    all_files = os.listdir(img_dir)
    img_files = [f for f in all_files if Path(f).suffix.lower() in valid_extensions]
    
    if not img_files:
        print(f"⚠️ 警告: 在 {img_dir} 中没有找到任何有效格式的图片！")
        return

    corrupted_images = 0
    missing_labels = 0
    total_checked = 0

    for img_name in img_files:
        total_checked += 1
        img_path = os.path.join(img_dir, img_name)
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"[图片损坏] 无法加载或解码: {img_path}")
            corrupted_images += 1
            continue
            
        # 2. 检查图片尺寸是否异常（比如 0 字节文件）
        if img.shape[0] == 0 or img.shape[1] == 0:
            print(f"[尺寸异常] 图片高或宽为0: {img_path}")
            corrupted_images += 1
            continue

        # 3. 检查是否有对应的边界框标注文件 (.txt)
        # 即使是负样本（没有海鹦的纯背景图），通常也建议放一个空的 .txt 文件
        stem_name = Path(img_name).stem
        label_path = os.path.join(lbl_dir, f"{stem_name}.txt")
        
        if not os.path.exists(label_path):
            print(f"⚠️ [缺少标注] 图片有，但找不到对应的标签文件: {label_path}")
            missing_labels += 1

    # 汇总报告
    print(f"\n📊 {split_name} 检查报告:")
    print(f"  - 共扫描图片: {total_checked} 张")
    print(f"  - 损坏/无法读取的图片: {corrupted_images} 张")
    print(f"  - 缺失标签（.txt）的图片: {missing_labels} 张")
    
    if corrupted_images == 0 and missing_labels == 0:
        print(f"✅ {split_name} 完美通过检查！")
    else:
        print(f"❌ {split_name} 存在异常，请根据上方输出修复。")

if __name__ == "__main__":
    # 分别检查 train 和 val 文件夹
    for split in ["train", "val", "test"]:
        check_split(split)