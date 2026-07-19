import pytest
import torch

from src.compliance.model_validator import (
    ModelComplianceError,
    validate_loaded_model,
    validate_model_name,
)


class MockParameter:
    def __init__(self, count: int) -> None:
        self.count = count

    def numel(self) -> int:
        return self.count


class MockModel:
    def __init__(self, counts: list[int]) -> None:
        self.counts = counts

    def parameters(self) -> list[MockParameter]:
        return [MockParameter(count) for count in self.counts]


def test_model_under_limit_passes_actual_parameter_count() -> None:
    compliance = validate_loaded_model(
        MockModel([400_000_000, 196_000_000]),
        model_name="Qwen/Qwen3-Embedding-0.6B",
        parameter_limit=1_000_000_000,
    )

    assert compliance.parameter_count == 596_000_000
    assert compliance.compliant is True


def test_model_over_limit_is_rejected() -> None:
    with pytest.raises(ModelComplianceError, match="exceeding"):
        validate_loaded_model(
            MockModel([1_000_000_001]),
            model_name="example/embedding-model",
            parameter_limit=1_000_000_000,
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen/Qwen3-Embedding-4B",
        "Qwen/Qwen3-Embedding-8B",
        "vendor/model-4b-quantized",
    ],
)
def test_forbidden_model_sizes_are_rejected_before_loading(
    model_name: str,
) -> None:
    with pytest.raises(ModelComplianceError, match="not allowed"):
        validate_model_name(model_name)

