"""Keep extraction tests off the live emotion-tagging model."""

import pytest


@pytest.fixture(autouse=True)
def _stub_emotion_tagging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.services.emotions.tag_emotions_with_llm",
        lambda text: [],
    )
