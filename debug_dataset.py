# ── PASTE THIS AS A NEW CELL IN YOUR KAGGLE NOTEBOOK ──────────────────────
# Run this BEFORE loading the dataset to see exactly what files exist

import os, glob
from pathlib import Path

# Change this to your actual folder path
CHECK_DIR = '/kaggle/input/crack500-20220509t090436z-0/CRACK500/valdata'

# Step 1: resolve nested folders
def resolve_dir(path):
    if not os.path.isdir(path): return path
    items = os.listdir(path)
    if len(items) == 1 and os.path.isdir(os.path.join(path, items[0])):
        return resolve_dir(os.path.join(path, items[0]))
    return path

CHECK_DIR = resolve_dir(CHECK_DIR)
print('Resolved dir:', CHECK_DIR)

# Step 2: list all files
all_files = sorted(os.listdir(CHECK_DIR))
print(f'\nTotal files: {len(all_files)}')
print('First 10 files:')
for f in all_files[:10]:
    print(' ', f)

# Step 3: separate images vs masks
imgs  = [f for f in all_files if f.endswith('.jpg') and '_mask' not in f]
masks = [f for f in all_files if '_mask' in f]
print(f'\nImages found : {len(imgs)}')
print(f'Masks  found : {len(masks)}')
print('\nFirst 3 images:', imgs[:3])
print('First 3 masks :', masks[:3])

# Step 4: test if stems match
print('\nStem matching test (first 3 images):')
for img in imgs[:3]:
    stem       = Path(img).stem                    # e.g. 20160222_080850
    mask_name  = stem + '_mask.png'                # expected mask filename
    mask_found = mask_name in all_files
    print(f'  {img}  →  looking for [{mask_name}]  →  {"FOUND" if mask_found else "MISSING"}')
