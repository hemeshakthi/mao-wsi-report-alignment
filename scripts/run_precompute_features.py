import argparse
import pandas as pd
from pathlib import Path
import torch

from src.utils.config import load_config
from src.representation.vision_encoder import Virchow2Encoder
from src.representation.text_encoder import BioClinicalBERTEncoder
from src.representation.feature_extraction import build_pilot_manifest, run_pilot_extraction

def main():
    parser = argparse.ArgumentParser(description="Precompute features (Phase 3)")
    parser.add_argument("--config", type=str, default="configs", help="Config directory")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory base")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--smoke-test", action="store_true", help="Run a toy-scale smoke test")
    args = parser.parse_args()

    arch_cfg = load_config("architecture")
    data_cfg = load_config("datasets")

    paths = data_cfg.get("paths", {})
    metadata_dir = Path(paths.get("processed_metadata", "data/processed/metadata"))
    reports_dir = Path(paths.get("raw_reports", "data/raw/reports"))
    cache_dir = Path(paths.get("cache_embeddings", "data/cache/embeddings"))
    raw_wsi_dir = Path(paths.get("raw_wsi", "data/raw/wsi"))

    if args.smoke_test:
        print("[SMOKE TEST] Mocking pilot manifest and extraction...")
        # Create dummy manifest and cache directly
        cache_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        manifest_out = metadata_dir / "pilot_manifest.json"
        
        # Create a tiny fake manifest with 8 items
        records = []
        for i in range(10):
            split = "train" if i < 8 else ("val" if i == 8 else "test")
            records.append({"patient_id": f"P{i}", "file_uuid": f"F{i}", "wsi_filename": f"test{i}.svs", "report_text": "Fake report.", "split": split})
        df = pd.DataFrame(records)
        df.to_json(manifest_out, orient="records")
        
        from src.representation.feature_cache import SlideCache, write_slide_cache
        import numpy as np
        for i in range(10):
            cache = SlideCache(
                patient_id=f"P{i}", slide_id=f"F{i}", report_id=f"P{i}",
                patch_embeddings=np.random.randn(5, 2560).astype(np.float32),
                patch_coordinates=np.array([[0,0], [1,1], [2,2], [3,3], [4,4]], dtype=np.int32),
                phrase_embeddings=np.random.randn(2, 768).astype(np.float32),
                phrase_texts=["Fake", "report"],
                objective_power=20.0
            )
            write_slide_cache(cache_dir, cache)
        print(f"[SMOKE TEST] Generated mock cache at {cache_dir}")
        return

    gdc_sample_sheet_path = metadata_dir / "gdc_sample_sheet.tsv"
    
    manifest = build_pilot_manifest(
        gdc_sample_sheet_path=gdc_sample_sheet_path,
        reports_path=reports_dir
    )
    
    manifest_out = metadata_dir / "pilot_manifest.json"
    manifest.to_json(manifest_out, orient="records")
    
    vision_encoder = Virchow2Encoder.from_pretrained(arch_cfg["vision_encoder"]["huggingface_id"])
    text_encoder = BioClinicalBERTEncoder.from_pretrained(arch_cfg["text_encoder"]["huggingface_id"])
    
    results = run_pilot_extraction(
        manifest=manifest,
        vision_encoder=vision_encoder,
        text_encoder=text_encoder,
        cache_dir=cache_dir,
        raw_wsi_dir=raw_wsi_dir,
        device=args.device,
        architecture_config=arch_cfg
    )
    print("Extraction complete.")
    print(results)

if __name__ == "__main__":
    main()
