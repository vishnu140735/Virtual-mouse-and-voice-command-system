"""Tests for Phase 6 build and release tooling (offline, no network)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# ---------------------------------------------------------------------------
# scripts/first_run.py tests
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestFirstRunDownloader:

    def test_vosk_skips_if_already_exists(self, tmp_path):
        """Should not re-download if model directory exists."""
        from scripts.first_run import download_vosk_model
        fake_model_dir = tmp_path / "vosk-model-small-en-us-0.15"
        fake_model_dir.mkdir()

        with patch("scripts.first_run.VOSK_MODEL_DIR", fake_model_dir), \
             patch("scripts.first_run.MODELS_DIR", tmp_path), \
             patch("urllib.request.urlretrieve") as mock_dl:
            result = download_vosk_model(force=False)

        mock_dl.assert_not_called()
        assert result == fake_model_dir

    def test_whisper_skips_if_already_exists(self, tmp_path):
        from scripts.first_run import download_whisper_model
        fake_model_dir = tmp_path / "faster-whisper-tiny"
        fake_model_dir.mkdir()

        with patch("scripts.first_run.WHISPER_MODEL_DIR", fake_model_dir):
            result = download_whisper_model(force=False)

        assert result == fake_model_dir

    def test_patch_model_paths_writes_json(self, tmp_path):
        from scripts import first_run as fr
        with patch.object(fr, "APP_DATA", tmp_path), \
             patch.object(fr, "VOSK_MODEL_DIR", tmp_path / "vosk"), \
             patch.object(fr, "WHISPER_MODEL_DIR", tmp_path / "whisper"), \
             patch.object(fr, "MODELS_DIR", tmp_path / "models"):
            fr.patch_model_paths()

        config_file = tmp_path / "VirtualMouse" / "model_paths.json"
        assert config_file.exists()
        data = json.loads(config_file.read_text(encoding="utf-8"))
        assert "vosk_model_path" in data
        assert "whisper_model_path" in data
        assert "models_dir" in data

    def test_model_paths_json_has_correct_structure(self, tmp_path):
        from scripts import first_run as fr
        with patch.object(fr, "APP_DATA", tmp_path), \
             patch.object(fr, "VOSK_MODEL_DIR", tmp_path / "vosk"), \
             patch.object(fr, "WHISPER_MODEL_DIR", tmp_path / "whisper"), \
             patch.object(fr, "MODELS_DIR", tmp_path / "models"):
            fr.patch_model_paths()

        config = json.loads((tmp_path / "VirtualMouse" / "model_paths.json").read_text(encoding="utf-8"))
        assert Path(config["vosk_model_path"]) == tmp_path / "vosk"
        assert Path(config["whisper_model_path"]) == tmp_path / "whisper"


# ---------------------------------------------------------------------------
# scripts/build.py tests
# ---------------------------------------------------------------------------

class TestBuildScript:

    def test_spec_content_contains_main(self):
        from scripts.build import _generate_spec
        spec = _generate_spec()
        assert "main.py" in spec

    def test_spec_content_excludes_bloat(self):
        from scripts.build import _generate_spec
        spec = _generate_spec()
        assert "matplotlib" in spec
        assert "excludes" in spec

    def test_spec_content_has_hidden_imports(self):
        from scripts.build import _generate_spec
        spec = _generate_spec()
        assert "mediapipe" in spec
        assert "cv2" in spec
        assert "sounddevice" in spec
        assert "faster_whisper" in spec

    def test_spec_content_one_folder_mode(self):
        from scripts.build import _generate_spec
        spec = _generate_spec()
        assert "COLLECT" in spec     # one-folder mode uses COLLECT
        assert "exclude_binaries=True" in spec

    def test_spec_no_console_window(self):
        from scripts.build import _generate_spec
        spec = _generate_spec()
        assert "console=False" in spec


# ---------------------------------------------------------------------------
# GitHub Actions YAML syntax checks (structural, offline)
# ---------------------------------------------------------------------------

class TestGithubActionsYaml:

    def _load_yaml(self, filename: str) -> dict:
        """Load a workflow YAML using PyYAML if available, else raw text check."""
        wf_path = Path(__file__).parent.parent / ".github" / "workflows" / filename
        assert wf_path.exists(), f"Workflow file missing: {wf_path}"
        try:
            import yaml
            return yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        except ImportError:
            return {"_raw": wf_path.read_text(encoding="utf-8")}

    def test_ci_yml_exists(self):
        path = Path(__file__).parent.parent / ".github" / "workflows" / "ci.yml"
        assert path.exists()

    def test_release_yml_exists(self):
        path = Path(__file__).parent.parent / ".github" / "workflows" / "release.yml"
        assert path.exists()

    def test_ci_has_three_jobs(self):
        data = self._load_yaml("ci.yml")
        if "_raw" in data:
            assert "lint" in data["_raw"]
            assert "test" in data["_raw"]
            assert "build" in data["_raw"]
        else:
            assert "lint" in data["jobs"]
            assert "test" in data["jobs"]
            assert "build" in data["jobs"]

    def test_ci_runs_on_windows(self):
        data = self._load_yaml("ci.yml")
        raw = data.get("_raw", str(data))
        assert "windows-latest" in raw

    def test_release_triggers_on_tag(self):
        data = self._load_yaml("release.yml")
        raw = data.get("_raw", str(data))
        assert "tags" in raw
        assert "v[0-9]" in raw

    def test_release_creates_github_release(self):
        path = Path(__file__).parent.parent / ".github" / "workflows" / "release.yml"
        content = path.read_text(encoding="utf-8")
        assert "action-gh-release" in content or "softprops" in content

    def test_changelog_exists(self):
        path = Path(__file__).parent.parent / "CHANGELOG.md"
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "v1.0.0" in content
        assert "Added" in content

    def test_build_script_exists(self):
        path = Path(__file__).parent.parent / "scripts" / "build.py"
        assert path.exists()

    def test_first_run_script_exists(self):
        path = Path(__file__).parent.parent / "scripts" / "first_run.py"
        assert path.exists()
