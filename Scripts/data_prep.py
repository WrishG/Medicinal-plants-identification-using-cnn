# data_prep.py
import os, shutil, imghdr, random

# 1️⃣ CONFIG
SOURCE_DIR = r"C:\Users\wrish\ML Projects here\Medicinal plants identification using cnn\Datasets\V1 dataset"    # your raw folder, subfolders = classes
WORK_DIR   = r"C:\Users\wrish\ML Projects here\Medicinal plants identification using cnn\Datasets\tts_data"    # will hold train/val/test splits
IMAGE_EXTS = {'jpg','jpeg','png','bmp'}
TRAIN_PCT, VAL_PCT, TEST_PCT = 0.8, 0.1, 0.1
SEED = 42

# 2️⃣ CLEAN & COLLECT
classes = [d for d in os.listdir(SOURCE_DIR)
           if os.path.isdir(os.path.join(SOURCE_DIR, d))]

for cls in classes:
    src_cls = os.path.join(SOURCE_DIR, cls)
    for fname in os.listdir(src_cls):
        path = os.path.join(src_cls, fname)
        if not os.path.isfile(path): continue
        ext = imghdr.what(path)
        if ext not in IMAGE_EXTS:
            print("Removing invalid:", path)
            os.remove(path)

# 3️⃣ SPLIT AND COPY
random.seed(SEED)
for cls in classes:
    images = [f for f in os.listdir(os.path.join(SOURCE_DIR,cls))
              if os.path.isfile(os.path.join(SOURCE_DIR,cls,f))]
    random.shuffle(images)
    n = len(images)
    t, v = int(TRAIN_PCT*n), int((TRAIN_PCT+VAL_PCT)*n)
    splits = {
        'train': images[:t],
        'val':   images[t:v],
        'test':  images[v:]
    }
    for split, files in splits.items():
        dst_dir = os.path.join(WORK_DIR, split, cls)
        os.makedirs(dst_dir, exist_ok=True)
        for fname in files:
            src = os.path.join(SOURCE_DIR, cls, fname)
            dst = os.path.join(dst_dir, fname)
            shutil.copy2(src, dst)

print("Data prep done. Train/val/test folders created under", WORK_DIR)
