import os
import json
import h5py
from PIL import Image

data_dir = os.path.join(os.path.dirname(__file__), 'data')
report_file = os.path.join(data_dir, 'reports', 'frontend_data.json')

with open(report_file, 'r', encoding='utf-8') as f:
    cases = json.load(f)

print(f"=== VERIFICATION OF ALL {len(cases)} REAL PATIENT CASES ===")
for idx, c in enumerate(cases):
    uuid = c['id']
    patient = c['patient_id']
    img_path = os.path.join(data_dir, 'images', f"{uuid}.jpg")
    h5_path = os.path.join(data_dir, 'embeddings', f"{uuid}.h5")
    
    img_ok = os.path.exists(img_path)
    h5_ok = os.path.exists(h5_path)
    
    img_size = Image.open(img_path).size if img_ok else None
    
    n_patches, n_phrases = 0, 0
    if h5_ok:
        with h5py.File(h5_path, 'r') as h:
            n_patches = h['patch_coordinates'].shape[0]
            n_phrases = h['phrase_embeddings'].shape[0]
            
    print(f"Case #{idx+1}: [{patient}] UUID: {uuid[:8]}...")
    print(f"  Image: {img_size} | Patches: {n_patches} | Phrases: {n_phrases} | Report len: {len(c['report_text'])}")
