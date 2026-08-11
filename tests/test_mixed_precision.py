import pytest
import torch

from src.learning.mixed_precision import MixedPrecisionPolicy


class TestMixedPrecisionPolicy:
    def test_default_construction(self):
        policy = MixedPrecisionPolicy(device_type="cpu")
        assert policy.encoder_dtype == torch.float16
        assert policy.SINKHORN_DTYPE == torch.float32

    def test_sinkhorn_dtype_is_not_a_constructor_argument(self):
        # structural guarantee: there is no way to pass a sinkhorn dtype at all
        import inspect
        sig = inspect.signature(MixedPrecisionPolicy.__init__)
        assert "sinkhorn_dtype" not in sig.parameters

    def test_sinkhorn_dtype_class_attribute_is_always_fp32(self):
        for encoder_dtype in (torch.float16, torch.bfloat16, torch.float32):
            policy = MixedPrecisionPolicy(encoder_dtype=encoder_dtype, device_type="cpu")
            assert policy.SINKHORN_DTYPE == torch.float32

    def test_invalid_encoder_dtype_raises(self):
        with pytest.raises(ValueError, match="encoder_dtype"):
            MixedPrecisionPolicy(encoder_dtype=torch.int32, device_type="cpu")

    def test_invalid_device_type_raises(self):
        with pytest.raises(ValueError, match="device_type"):
            MixedPrecisionPolicy(device_type="tpu")

    def test_encoder_autocast_is_usable_as_context_manager(self):
        policy = MixedPrecisionPolicy(encoder_dtype=torch.bfloat16, device_type="cpu")
        with policy.encoder_autocast():
            x = torch.randn(2, 2) @ torch.randn(2, 2)
        assert x is not None  # ran without raising

    def test_sinkhorn_autocast_is_usable_as_context_manager(self):
        policy = MixedPrecisionPolicy(device_type="cpu")
        with policy.sinkhorn_autocast():
            x = torch.randn(2, 2) @ torch.randn(2, 2)
        assert x.dtype == torch.float32  # autocast disabled -> no dtype casting occurs

    def test_fp32_encoder_dtype_makes_autocast_a_no_op(self):
        policy = MixedPrecisionPolicy(encoder_dtype=torch.float32, device_type="cpu")
        with policy.encoder_autocast():
            x = torch.randn(2, 2, dtype=torch.float32) @ torch.randn(2, 2, dtype=torch.float32)
        assert x.dtype == torch.float32
