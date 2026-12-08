import copy

import pytest

from palabra_ai import Palabra, build_task
from test_sts_session import FakeServer, _fake_region

DOCS_PIPELINE = {
    "transcription": {"source_language": "it", "diarize_speakers": False},
    "translations": [
        {
            "target_language": "en",
            "translation_model": "delta2",
            "speech_generation": {
                "voice_cloning": False,
                "voice_id": "default_low",
                "voice_timbre_detection": {
                    "enabled": False,
                    "high_timbre_voices": ["default_high"],
                    "low_timbre_voices": ["default_low"],
                },
            },
        }
    ],
    "allowed_message_types": [
        "translated_transcription",
        "partial_transcription",
        "partial_translated_transcription",
        "validated_transcription",
    ],
}


@pytest.fixture
def palabra():
    return Palabra(api_key="test-key")


def test_build_task_delta2_is_the_docs_preset():
    assert build_task("it", "en", delta2=True)["pipeline"] == DOCS_PIPELINE


def test_build_task_without_delta2_is_unchanged():
    task = build_task("en", ["es", "fr"])
    pipeline = task["pipeline"]
    assert pipeline["transcription"] == {"source_language": "en"}
    assert all("translation_model" not in tr for tr in pipeline["translations"])
    assert all(tr["speech_generation"] == {} for tr in pipeline["translations"])
    assert "partial_translated_transcription" not in pipeline["allowed_message_types"]


def test_build_task_delta2_options_and_overrides_win():
    task = build_task(
        "en",
        {"es": {}, "fr": {"translation_model": "delta2", "speech_generation": {"voice_id": "default_high"}}},
        delta2=True,
        voice_cloning=True,
        transcription={"diarize_speakers": True},
        message_types=["translated_transcription"],
    )
    pipeline = task["pipeline"]
    es, fr = pipeline["translations"]
    assert es["translation_model"] == fr["translation_model"] == "delta2"
    assert es["speech_generation"]["voice_cloning"] is True
    assert fr["speech_generation"]["voice_id"] == "default_high"
    assert pipeline["transcription"]["diarize_speakers"] is True
    assert pipeline["allowed_message_types"] == ["translated_transcription"]


@pytest.mark.parametrize("model", ["auto", "gamma", None])
def test_build_task_delta2_rejects_another_model(model):
    with pytest.raises(ValueError, match=r'translation_model "delta2".*fr: '):
        build_task("en", {"es": {}, "fr": {"translation_model": model}}, delta2=True)


def test_task_dict_is_checked_with_delta2(palabra):
    task = build_task("en", ["es", "fr"], delta2=True)
    palabra.translation(task=task, delta2=True)

    task["pipeline"]["translations"][1]["translation_model"] = "auto"
    with pytest.raises(ValueError, match="fr: auto"):
        palabra.translation(task=task, delta2=True)
    palabra.translation(task=task)  # no flag, no lock

    with pytest.raises(ValueError, match="no target languages"):
        palabra.translation(task={"pipeline": {"translations": []}}, delta2=True)


async def test_session_stays_on_delta2(palabra, monkeypatch):
    async with FakeServer() as srv:
        _fake_region(monkeypatch, srv)

        async with palabra.translation("en", ["es", "fr"], delta2=True) as s:
            assert srv.task == build_task("en", ["es", "fr"], delta2=True)

            changed = copy.deepcopy(s.task)
            changed["pipeline"]["translations"][0]["translation_model"] = "auto"
            with pytest.raises(ValueError, match="es: auto"):
                await s.set_task(changed)

            added = copy.deepcopy(s.task)
            added["pipeline"]["translations"].append({"target_language": "de"})
            with pytest.raises(ValueError, match="de: not set"):
                await s.set_task(added)

            s.task["pipeline"]["translations"][1].pop("translation_model")
            with pytest.raises(ValueError, match="fr: not set"):
                await s.resume()
            s.task["pipeline"]["translations"][1]["translation_model"] = "delta2"

            voice = copy.deepcopy(s.task)
            voice["pipeline"]["translations"][0]["speech_generation"]["voice_id"] = "default_high"
            await s.set_task(voice)
            await s.get_task()
            async for ev in s:
                if ev.type == "current_task":
                    break

        assert srv.commands.count("set_task") == 2
        assert srv.task == voice
