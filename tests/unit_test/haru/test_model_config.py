# SPDX-License-Identifier: Apache-2.0
"""Checkpoint validation before Haru engine initialization."""

import pytest
from pydantic import ValidationError

from sglang_omni.models.haru.model_config import HaruConfig


@pytest.mark.parametrize("model_type", [{}, {"model_type": "haru"}])
def test_load_haru_checkpoint(model_type: dict[str, str]) -> None:
    """Haru checkpoints must load even when older configs omit model_type."""
    config = HaruConfig.model_validate(
        {"lm": {"hidden_size": 2560, "vocab_size": 248320}, **model_type}
    )
    assert config.codec.frame_samples == config.frame_samples == 3200


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"model_type": "other"}, "model_type"),
        ({"codec": {"ratios": [8, 5, 5, 4, 2]}}, "codec ratios"),
    ],
)
def test_reject_incompatible_checkpoint(
    overrides: dict[str, str | dict[str, list[int]]], error: str
) -> None:
    """The loader previously accepted a wrong model type or mismatched codec stride."""
    with pytest.raises(ValidationError, match=error):
        HaruConfig.model_validate(
            {"lm": {"hidden_size": 2560, "vocab_size": 248320}, **overrides}
        )
