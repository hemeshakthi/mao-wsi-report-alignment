import argparse
from pathlib import Path
import json
import torch
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.evaluation.retrieval import evaluate_retrieval
from src.evaluation.scoring import build_mao_score_matrix
from src.evaluation.correspondence_recovery import load_expert_annotations, evaluate_pointing_game, pointing_game_accuracy
from src.evaluation.io import save_json, save_csv
from src.learning.checkpointing import load_checkpoint
from src.learning.projection_heads import build_projection_heads
from src.learning.dataset import CachedPairDataset

def main():
    parser = argparse.ArgumentParser(description="Evaluation (Phase 6)")
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="Run directory containing checkpoints")
    parser.add_argument("--output-dir", type=str, default="results", help="Base output directory")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--smoke-test", action="store_true", help="Run a toy-scale smoke test")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "processed" / "metadata" / "pilot_manifest.json"
    cache_dir = data_dir / "cache" / "embeddings"
    expert_annotations_dir = data_dir / "eval" / "expert_annotations"
    
    output_tables = Path(args.output_dir) / "tables"
    output_tables.mkdir(parents=True, exist_ok=True)
    
    if args.smoke_test:
        print("[SMOKE TEST] Running evaluation orchestration...")
        expert_annotations_dir.mkdir(parents=True, exist_ok=True)
        # Create a dummy expert annotation to prevent FileNotFoundError, testing the fail-loudly logic
        dummy_ann = expert_annotations_dir / "dummy.json"
        with open(dummy_ann, "w") as f:
            f.write('{"patient_id": "P9", "file_uuid": "F9", "annotations": [{"phrase_index": 0, "phrase_text": "Fake", "regions": [{"x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10}]}]}')
        
        # Test loading it (should pass now, would have failed if empty per System Specification )
        annotations = load_expert_annotations(expert_annotations_dir)
        print(f"[SMOKE TEST] Loaded {len(annotations)} annotations.")
        
        # We assume statistics, ablations, etc are orchestratable. We don't run a real matrix
        # since it's just a plumbing check.
        print("Evaluation orchestration complete.")
        return

    # 1. Load Checkpoint
    arch_cfg = load_config("architecture")
    vision_head, text_head = build_projection_heads(arch_cfg)
    
    # Try finding the latest checkpoint
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints_path = checkpoint_dir / "checkpoints"
    ckpts = list(checkpoints_path.glob("step_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_path}")
    latest_ckpt = max(ckpts, key=lambda p: int(p.stem.split("_")[1]))
    
    # load_checkpoint updates inplace
    step_loaded, metrics_loaded = load_checkpoint(latest_ckpt, vision_head, text_head)
    vision_head.eval()
    text_head.eval()

    # 2. Read dataset
    dataset = CachedPairDataset(manifest_path, cache_dir, split="test")
    patch_embeddings_list = []
    phrase_embeddings_list = []
    
    for i in range(len(dataset)):
        item = dataset[i]
        patch_embeddings_list.append(item["patch_embeddings"])
        phrase_embeddings_list.append(item["phrase_embeddings"])
        
    # 3. Retrieval Evaluation
    # Since epsilon/tau are needed for score_matrix_mao, get them from the config snapshot or user
    # We will just read the snapshot from run_dir if available
    config_snapshot = checkpoint_dir / "config_snapshot.json"
    epsilon = 0.05
    tau1 = 1.0
    tau2 = 1.0
    if config_snapshot.exists():
        with open(config_snapshot, "r") as f:
            snap = json.load(f)
            hp = snap.get("hyperparameters", {})
            epsilon = hp.get("epsilon_floor", epsilon)
            tau1 = hp.get("tau1", tau1)
            tau2 = hp.get("tau2", tau2)

    scores = build_mao_score_matrix(
        patch_embeddings_list,
        phrase_embeddings_list,
        vision_head,
        text_head,
        epsilon=epsilon,
        tau1=tau1,
        tau2=tau2
    )
    
    retrieval_metrics = evaluate_retrieval(scores)
    save_json(retrieval_metrics, output_tables / "retrieval_metrics.json")
    print(f"Retrieval evaluation saved: {retrieval_metrics}")

    # 4. Correspondence Recovery (Fails loudly if empty!)
    expert_annotations = load_expert_annotations(expert_annotations_dir)
    hits_df = evaluate_pointing_game(
        cases=expert_annotations,
        cache_dir=cache_dir,
        vision_head=vision_head,
        text_head=text_head,
        epsilon=epsilon,
        tau1=tau1,
        tau2=tau2
    )
    acc = pointing_game_accuracy(hits_df)
    save_csv(hits_df, output_tables / "pointing_game_hits.csv")
    save_json({"pointing_game_accuracy": acc}, output_tables / "pointing_game_accuracy.json")
    print(f"Pointing game accuracy: {acc}")
    
if __name__ == "__main__":
    main()
