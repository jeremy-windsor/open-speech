"""Safety checks for direct TTS model loading."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from src.services.tts import load_tts_model


def test_failed_unload_prevents_replacement_tts_load():
    router = MagicMock()
    router.loaded_models.return_value = [SimpleNamespace(model="piper/en_US-lessac-medium")]
    router.unload_model.side_effect = RuntimeError("Piper is still in memory")

    with pytest.raises(HTTPException) as error:
        load_tts_model(
            settings=SimpleNamespace(tts_enabled=True),
            tts_router=router,
            model_id="qwen3/0.6b-custom-voice",
        )

    assert error.value.status_code == 500
    router.load_model.assert_not_called()


def test_the_old_load_route_keeps_the_pinned_tts_model(monkeypatch):
    # docs/API.md: a load first unloads the other loaded TTS models, except the pinned TTS_MODEL.
    from src.config import settings

    monkeypatch.setattr(settings, "os_pin_default_models", True)
    monkeypatch.setattr(settings, "tts_model", "kokoro")
    router = MagicMock()
    router.loaded_models.return_value = [SimpleNamespace(model="kokoro"), SimpleNamespace(model="piper/en_US-lessac-medium")]

    load_tts_model(settings=SimpleNamespace(tts_enabled=True), tts_router=router, model_id="pocket-tts")

    assert [call.args[0] for call in router.unload_model.call_args_list] == ["piper/en_US-lessac-medium"]
    router.load_model.assert_called_once_with("pocket-tts")
