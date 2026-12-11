import pytest

from src.learning.hyperparameters import TrainingHyperparameters


def _valid_kwargs(**overrides):
    kwargs = dict(
        learning_rate=5e-4,
        epsilon_start=1.0,
        epsilon_floor=0.1,
        tau1=1.0,
        tau2=1.0,
        gamma=0.5,
        total_steps=100,
    )
    kwargs.update(overrides)
    return kwargs


class TestTrainingHyperparametersValidation:
    def test_valid_construction_succeeds(self):
        hp = TrainingHyperparameters(**_valid_kwargs())
        assert hp.batch_size == 8
        assert hp.weight_decay == 0.01

    def test_learning_rate_below_range_raises(self):
        with pytest.raises(ValueError, match="learning_rate"):
            TrainingHyperparameters(**_valid_kwargs(learning_rate=1e-5))

    def test_learning_rate_above_range_raises(self):
        with pytest.raises(ValueError, match="learning_rate"):
            TrainingHyperparameters(**_valid_kwargs(learning_rate=1e-2))

    def test_learning_rate_at_boundaries_succeeds(self):
        TrainingHyperparameters(**_valid_kwargs(learning_rate=1e-4))
        TrainingHyperparameters(**_valid_kwargs(learning_rate=1e-3))

    def test_wrong_weight_decay_raises(self):
        with pytest.raises(ValueError, match="weight_decay"):
            TrainingHyperparameters(**_valid_kwargs(), weight_decay=0.1)

    def test_batch_size_below_range_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            TrainingHyperparameters(**_valid_kwargs(), batch_size=4)

    def test_batch_size_above_range_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            TrainingHyperparameters(**_valid_kwargs(), batch_size=32)

    def test_batch_size_at_boundaries_succeeds(self):
        TrainingHyperparameters(**_valid_kwargs(), batch_size=8)
        TrainingHyperparameters(**_valid_kwargs(), batch_size=16)

    def test_epsilon_floor_greater_than_start_raises(self):
        with pytest.raises(ValueError, match="epsilon_floor"):
            TrainingHyperparameters(**_valid_kwargs(epsilon_start=0.1, epsilon_floor=1.0))

    def test_epsilon_floor_equal_to_start_is_allowed(self):
        TrainingHyperparameters(**_valid_kwargs(epsilon_start=0.5, epsilon_floor=0.5))

    def test_non_positive_epsilon_raises(self):
        with pytest.raises(ValueError):
            TrainingHyperparameters(**_valid_kwargs(epsilon_start=0.0))
        with pytest.raises(ValueError):
            TrainingHyperparameters(**_valid_kwargs(epsilon_floor=-0.1))

    def test_non_positive_tau_raises(self):
        with pytest.raises(ValueError, match="tau"):
            TrainingHyperparameters(**_valid_kwargs(tau1=0.0))
        with pytest.raises(ValueError, match="tau"):
            TrainingHyperparameters(**_valid_kwargs(tau2=-1.0))

    def test_non_positive_gamma_raises(self):
        with pytest.raises(ValueError, match="gamma"):
            TrainingHyperparameters(**_valid_kwargs(gamma=0.0))

    def test_non_positive_total_steps_raises(self):
        with pytest.raises(ValueError, match="total_steps"):
            TrainingHyperparameters(**_valid_kwargs(total_steps=0))

    def test_zero_gradient_accumulation_raises(self):
        with pytest.raises(ValueError, match="gradient_accumulation_steps"):
            TrainingHyperparameters(**_valid_kwargs(), gradient_accumulation_steps=0)

    def test_frozen_no_defaults_for_unfrozen_values(self):
        # epsilon_start/epsilon_floor/tau1/tau2/gamma have no defaults -- System Specification Section 5
        # requires these be empirically chosen, never silently guessed.
        import inspect
        sig = inspect.signature(TrainingHyperparameters.__init__)
        for name in ("epsilon_start", "epsilon_floor", "tau1", "tau2", "gamma", "learning_rate", "total_steps"):
            assert sig.parameters[name].default is inspect.Parameter.empty, f"{name} must have no default"
