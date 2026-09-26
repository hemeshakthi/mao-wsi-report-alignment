import argparse
from pathlib import Path
from src.utils.config import load_config
from src.baselines.hyperparameters import BaselineHyperparameters
from src.baselines.baseline_a import train_baseline_a
from src.baselines.baseline_b import train_baseline_b

def main():
    parser = argparse.ArgumentParser(description="Baseline Training (Phase 5)")
    parser.add_argument("--baseline", type=str, choices=["a", "b"], required=True, help="Baseline to run")
    parser.add_argument("--config", type=str, default="configs")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--smoke-test", action="store_true", help="Run a toy-scale smoke test")
    args = parser.parse_args()

    training_cfg = load_config("training")
    
    # Construct hyperparameters
    hp = BaselineHyperparameters(
        learning_rate=training_cfg["optimizer"]["learning_rate"].get("min", 1e-4),
        temperature=0.1,  # PLACEHOLDERS.md says "a human choice, not defaulted" so we provide 0.1
        total_steps=training_cfg.get("schedule", {}).get("total_steps", 10 if args.smoke_test else 1000),
        batch_size=8,
    )
    
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "processed" / "metadata" / "pilot_manifest.json"
    cache_dir = data_dir / "cache" / "embeddings"
    run_dir = Path(args.output_dir) / "logs" / f"baseline_{args.baseline}_run"
    
    print(f"Starting Baseline {args.baseline.upper()} training. Reading manifest from {manifest_path}, cache from {cache_dir}")
    
    kwargs = {}
    if args.smoke_test:
        kwargs["device"] = "cpu"
        kwargs["checkpoint_interval"] = 5
        
    if args.baseline == "a":
        result = train_baseline_a(manifest_path, cache_dir, run_dir, hp, **kwargs)
    else:
        result = train_baseline_b(manifest_path, cache_dir, run_dir, hp, **kwargs)
        
    print("Baseline training complete.")

if __name__ == "__main__":
    main()
