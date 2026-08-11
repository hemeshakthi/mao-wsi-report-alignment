import inspect

import pytest

from src.baselines.hyperparameters import BaselineHyperparameters


def _valid_kwargs(**overrides):
    kwargs = dict(learning_rate=5e-4, temperature=0.1, total_steps=100)
    kwargs.update(overrides)
    return kwargs


class TestBaselineHyperparameters:
    def test_valid_construction(self):
        hp = BaselineHyperparameters(**_valid_kwargs())
        assert hp.batch_size == 8
        assert hp.weight_decay == 0.01

    def test_learning_rate_out_of_range_raises(self):
        with pytest.raises(ValueError, match="learning_rate"):
            BaselineHyperparameters(**_valid_kwargs(learning_rate=1e-5))

    def test_wrong_weight_decay_raises(self):
        with pytest.raises(ValueError, match="weight_decay"):
            BaselineHyperparameters(**_valid_kwargs(), weight_decay=0.5)

    def test_batch_size_out_of_range_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            BaselineHyperparameters(**_valid_kwargs(), batch_size=100)

    def test_non_positive_temperature_raises(self):
        with pytest.raises(ValueError, match="temperature"):
            BaselineHyperparameters(**_valid_kwargs(temperature=0.0))

    def test_non_positive_total_steps_raises(self):
        with pytest.raises(ValueError, match="total_steps"):
            BaselineHyperparameters(**_valid_kwargs(total_steps=0))

    def test_zero_gradient_accumulation_raises(self):
        with pytest.raises(ValueError, match="gradient_accumulation_steps"):
            BaselineHyperparameters(**_valid_kwargs(), gradient_accumulation_steps=0)

    def test_temperature_has_no_default(self):
        sig = inspect.signature(BaselineHyperparameters.__init__)
        assert sig.parameters["temperature"].default is inspect.Parameter.empty
