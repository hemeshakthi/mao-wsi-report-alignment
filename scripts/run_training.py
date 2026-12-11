import argparse
from pathlib import Path
from src.utils.config import load_config
from src.learning.hyperparameters import TrainingHyperparameters
from src.learning.mixed_precision import MixedPrecisionPolicy
from src.learning.training_engine import train

def main():
    parser = argparse.ArgumentParser(description="MAO Training (Phase 4)")
    parser.add_argument("--config", type=str, default="configs")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--smoke-test", action="store_true", help="Run a toy-scale smoke test")
    args = parser.parse_args()

    training_cfg = load_config("training")
    
    # Construct hyperparameters, using defaults if tuning values are missing (as they are in frozen config)
    hp = TrainingHyperparameters(
        learning_rate=training_cfg["optimizer"]["learning_rate"].get("min", 1e-4),
        epsilon_start=training_cfg["mao_loss"]["epsilon_schedule"].get("start") or 0.1,
        epsilon_floor=training_cfg["mao_loss"]["epsilon_schedule"].get("floor") or 0.01,
        tau1=training_cfg["mao_loss"].get("tau_1") or 1.0,
        tau2=training_cfg["mao_loss"].get("tau_2") or 1.0,
        gamma=training_cfg["mao_loss"].get("gamma") or 0.1,
        total_steps=training_cfg.get("schedule", {}).get("total_steps", 10 if args.smoke_test else 1000),
        batch_size=2,
    )
    
    mp_policy = MixedPrecisionPolicy(device_type="cpu") if args.smoke_test else None

    # Resolve paths
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "processed" / "metadata" / "pilot_manifest.json"
    cache_dir = data_dir / "cache" / "embeddings"
    run_dir = Path(args.output_dir) / "logs" / "mao_run"
    
    print(f"Starting MAO training. Reading manifest from {manifest_path}, cache from {cache_dir}")
    
    result = train(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        run_dir=run_dir,
        hyperparameters=hp,
        mixed_precision_policy=mp_policy,
        device="cpu" if args.smoke_test else None,
        g1_check_interval=1 if args.smoke_test else 100,
        checkpoint_interval=5 if args.smoke_test else 500
    )
    print("Training complete.")

if __name__ == "__main__":
    main()
