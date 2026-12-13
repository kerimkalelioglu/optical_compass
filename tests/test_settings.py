"""Settings file: damaged content never stops the program, valid content is kept."""
import json
import os

import pytest

import main


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def test_missing_file_gives_defaults(clean_settings):
    s = main.load_settings()
    assert s["camera"] == 0 and s["profiles"] == {}


@pytest.mark.parametrize("content", ["{ not json", "[1, 2, 3]", "null"])
def test_unreadable_file_is_kept_aside(clean_settings, content):
    write(clean_settings, content)
    s = main.load_settings()
    assert s["profiles"] == {}
    assert os.path.exists(clean_settings + ".damaged")


def test_bad_fields_fall_back_to_defaults(clean_settings):
    write(clean_settings, json.dumps({
        "camera": "x", "resolution": "big", "averaging": -3, "snap": "yes", "hidden_kinds": "Edge",
        "profiles": {"cam1_1920x1080": {"px_per_mm": "abc", "crop": [1, 2]},
                     "cam0_640x480": {"px_per_mm": 0, "calibrated": True},
                     "cam2_1280x720": "garbage"}}))
    s = main.load_settings()
    assert (s["camera"], s["resolution"], s["averaging"], s["snap"], s["hidden_kinds"]) == \
        (0, [1920, 1080], 4, True, [])
    for p in s["profiles"].values():
        assert p == main.new_profile()


def test_valid_file_is_kept(clean_settings):
    prof = {"px_per_mm": 25.78, "calibrated": True, "cal_info": "mm paper", "crop": [522, 149, 968, 643]}
    write(clean_settings, json.dumps({"camera": 1, "resolution": [1920, 1080], "averaging": 8,
                                      "hidden_kinds": ["Edge"], "profiles": {"cam1_1920x1080": prof}}))
    s = main.load_settings()
    assert s["camera"] == 1 and s["averaging"] == 8 and s["hidden_kinds"] == ["Edge"]
    assert s["profiles"]["cam1_1920x1080"] == prof


def test_version_1_0_file_is_migrated(clean_settings):
    write(clean_settings, json.dumps({"camera": 0, "px_per_mm": 13.2, "calibrated": True, "crop": [5, 5, 600, 400]}))
    s = main.load_settings()
    assert s["profiles"]["cam0_1280x800"]["px_per_mm"] == 13.2
    assert "px_per_mm" not in s


def test_save_is_atomic_and_defaults_untouched(clean_settings):
    s = main.load_settings()
    s["profiles"]["x"] = main.new_profile()
    main.save_settings(s)
    assert json.load(open(clean_settings, encoding="utf-8"))["profiles"]["x"]["px_per_mm"] == main.DEFAULT_PPM
    assert not os.path.exists(clean_settings + ".tmp")
    assert main.DEFAULTS["profiles"] == {}
