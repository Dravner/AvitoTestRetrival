from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_SIZE_RE = re.compile(r"(?:^|[-_/])(4b|8b)(?:$|[-_/])", re.IGNORECASE)


class ModelComplianceError(RuntimeError):
    """Raised when a local model violates the configured restrictions."""


@dataclass(frozen=True, slots=True)
class ModelCompliance:
    model_name: str
    parameter_count: int
    parameter_limit: int
    compliant: bool
    local_inference: bool
    external_api_used: bool
    model_revision: str | None = None
    license: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)


def validate_model_name(model_name: str) -> None:
    if FORBIDDEN_SIZE_RE.search(model_name):
        raise ModelComplianceError(
            f"Forbidden model size in {model_name!r}: 4B and 8B "
            "models are not allowed even when quantized."
        )


def count_model_parameters(model: Any) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def validate_loaded_model(
    model: Any,
    *,
    model_name: str,
    parameter_limit: int,
    model_revision: str | None = None,
    license_name: str | None = None,
    source: str | None = None,
) -> ModelCompliance:
    validate_model_name(model_name)
    parameter_count = count_model_parameters(model)
    compliant = parameter_count <= parameter_limit
    compliance = ModelCompliance(
        model_name=model_name,
        parameter_count=parameter_count,
        parameter_limit=parameter_limit,
        compliant=compliant,
        local_inference=True,
        external_api_used=False,
        model_revision=model_revision,
        license=license_name,
        source=source,
    )
    if not compliant:
        raise ModelComplianceError(
            f"Model {model_name!r} has {parameter_count:,} parameters, exceeding "
            f"the configured limit of {parameter_limit:,}."
        )
    return compliance
