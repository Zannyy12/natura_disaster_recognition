import os
import shutil
import random
from ultralytics import YOLO

# --- CONFIGURATION ---
# Absolute path to your raw dataset folder inside OneDrive
SOURCE_DIR = "FinalDataset"
CLASSIFY_DIR = "split_dataset"
CLASSES = ["Fire", "Earthquake", "Flood"]
SPLIT_RATIO = 0.8  # 80% Train, 20% Validation

def split_classification_dataset():
    """Takes class folders filled with images and splits them into Train/Val chunks."""
    print("Restructuring class folders for YOLOv8 Classification layout...")
    
    # Setup subfolders layout
    for split in ["train", "val"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(CLASSIFY_DIR, split, cls), exist_ok=True)
            
    for cls in CLASSES:
        cls_source_path = os.path.join(SOURCE_DIR, cls)
        
        if not os.path.exists(cls_source_path):
            print(f"Warning: Could not find class folder: {cls_source_path}. Skipping.")
            continue
            
        # Collect all images inside this disaster folder
        all_images = [f for f in os.listdir(cls_source_path) if os.path.isfile(os.path.join(cls_source_path, f))]
        
        random.seed(42)  # For reproducible randomness
        random.shuffle(all_images)
        
        split_idx = int(len(all_images) * SPLIT_RATIO)
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]
        
        # Copy image streams to their new target split paths
        for split, images in [("train", train_images), ("val", val_images)]:
            for img in images:
                src_file = os.path.join(cls_source_path, img)
                dst_file = os.path.join(CLASSIFY_DIR, split, cls, img)
                shutil.copy(src_file, dst_file)
                
    print(f"Data split complete! Stored at: {CLASSIFY_DIR}")

def main():
    # 1. Structure the classification folders
    split_classification_dataset()
    
    # 2. Initialize the YOLOv8 Classification Model
    # Note the '-cls' suffix. This tells YOLO to build an image classifier rather than an object detector.
    print("Fetching pretrained YOLOv8 Nano Classification weights...")
    model = YOLO("yolov8n-cls.pt")
    
    # 3. Kicking off the neural network training run
    print("Ignition: Training your custom disaster image classifier...")
    model.train(
        data=CLASSIFY_DIR,     # For classification, pass the root directory path containing train/val
        epochs=50,             # Total training loops
        imgsz=224,             # Standard dimensions for YOLO image classification grids
        batch=16,              # Images processed concurrently
        device="cpu",          # Set to 0 if you have an NVIDIA graphics card running CUDA
        name="disaster_classifier"
    )
    
    print("Training run completed successfully!")
    print("Your best image classifier model is saved at: runs/classify/disaster_classifier/weights/best.pt")

if __name__ == "__main__":
    main()