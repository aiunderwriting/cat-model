"""Tests for lightweight LLM model identities."""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import ValidationError

from catmodel.llm.models import ModelSpec

MODEL = {
    "provider": "openai",
    "model_id": "gpt-test",
    "reasoning_effort": "medium",
    "max_output_tokens": 1000,
}


def test_model_spec_strips_identity_fields() -> None:
    spec = ModelSpec.model_validate(
        {**MODEL, "provider": " openai ", "model_id": " gpt-test "}
    )
    assert spec.identity == "openai/gpt-test"
    assert spec.model_dump(mode="json") == MODEL


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "   "),
        ("model_id", "\t\n"),
        ("provider", "unknown"),
        ("reasoning_effort", "extreme"),
        ("model_id", b"gpt-test"),
        ("max_output_tokens", 0),
        ("max_output_tokens", True),
        ("max_output_tokens", "100"),
        ("extra", True),
    ],
)
def test_model_spec_rejects_invalid_fields(field, value) -> None:
    with pytest.raises(ValidationError) as error:
        ModelSpec.model_validate({**MODEL, field: value})
    assert error.value.errors()[0]["loc"] == (field,)


def test_model_spec_requires_reasoning_effort() -> None:
    payload = MODEL.copy()
    del payload["reasoning_effort"]
    with pytest.raises(ValidationError, match="reasoning_effort"):
        ModelSpec.model_validate(payload)


def test_model_spec_is_frozen() -> None:
    spec = ModelSpec.model_validate(MODEL)
    with pytest.raises(ValidationError, match="frozen"):
        spec.model_id = "other"  # ty: ignore[invalid-assignment]


def test_llm_modules_have_a_cold_import_without_litellm() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import catmodel.llm\n"
                "import catmodel.llm.models\n"
                "import catmodel.llm.transport\n"
                "assert 'litellm' not in sys.modules\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
