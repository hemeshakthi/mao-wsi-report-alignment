import json

import pytest
import torch

from src.learning.checkpointing import TrainingLogger, load_checkpoint, save_checkpoint
from src.learning.projection_heads import LinearProjectionHead


class TestTrainingLogger:
    def test_creates_run_directory_structure(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run-1")
        assert logger.run_dir.exists()
        assert logger.checkpoints_dir.exists()

    def test_config_snapshot_round_trips(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run-1")
        logger.write_config_snapshot({"learning_rate": 5e-4, "batch_size": 8})
        with open(logger.config_path) as f:
            loaded = json.load(f)
        assert loaded == {"learning_rate": 5e-4, "batch_size": 8}

    def test_log_step_appends_jsonl(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run-1")
        logger.log_step({"step": 1, "loss": 2.5})
        logger.log_step({"step": 2, "loss": 2.1})

        lines = logger.metrics_path.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"step": 1, "loss": 2.5}
        assert json.loads(lines[1]) == {"step": 2, "loss": 2.1}


class TestSaveLoadCheckpoint:
    def test_round_trip_restores_weights(self, tmp_path):
        vision_head = LinearProjectionHead(10, 4)
        text_head = LinearProjectionHead(6, 4)
        optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)

        path = save_checkpoint(tmp_path, step=42, vision_head=vision_head, text_head=text_head, optimizer=optimizer)
        assert path.exists()
        assert path.name == "step_42.pt"

        new_vision_head = LinearProjectionHead(10, 4)
        new_text_head = LinearProjectionHead(6, 4)
        new_optimizer = torch.optim.AdamW(
            list(new_vision_head.parameters()) + list(new_text_head.parameters()), lr=1e-4
        )
        meta = load_checkpoint(path, new_vision_head, new_text_head, optimizer=new_optimizer)

        assert meta["step"] == 42
        for p1, p2 in zip(vision_head.parameters(), new_vision_head.parameters()):
            assert torch.allclose(p1, p2)
        for p1, p2 in zip(text_head.parameters(), new_text_head.parameters()):
            assert torch.allclose(p1, p2)

    def test_loading_missing_checkpoint_raises(self, tmp_path):
        vision_head = LinearProjectionHead(10, 4)
        text_head = LinearProjectionHead(6, 4)
        with pytest.raises(FileNotFoundError, match="Run Phase 4"):
            load_checkpoint(tmp_path / "does_not_exist.pt", vision_head, text_head)

    def test_extra_metadata_round_trips(self, tmp_path):
        vision_head = LinearProjectionHead(10, 4)
        text_head = LinearProjectionHead(6, 4)
        optimizer = torch.optim.AdamW(list(vision_head.parameters()) + list(text_head.parameters()), lr=1e-4)

        path = save_checkpoint(
            tmp_path, step=1, vision_head=vision_head, text_head=text_head, optimizer=optimizer,
            extra={"epsilon": 0.5},
        )
        meta = load_checkpoint(path, LinearProjectionHead(10, 4), LinearProjectionHead(6, 4))
        assert meta["extra"] == {"epsilon": 0.5}
