import tempfile
from pathlib import Path

from config import settings as cfg
from core.errors import ModelLoadError
from models import model_loader


def test_existing_weights_are_reused_without_download():
    with tempfile.TemporaryDirectory() as tmp:
        old_dir, old_min = cfg.WEIGHTS_DIR, cfg.MODEL_MIN_BYTES
        cfg.WEIGHTS_DIR, cfg.MODEL_MIN_BYTES = Path(tmp), 10
        try:
            (Path(tmp) / "m.pt").write_bytes(b"x" * 100)
            assert model_loader.ensure_weights("m.pt", url="http://invalid.invalid/none") == Path(tmp) / "m.pt"
        finally:
            cfg.WEIGHTS_DIR, cfg.MODEL_MIN_BYTES = old_dir, old_min


def test_download_failure_gives_friendly_error_and_cleans_up():
    with tempfile.TemporaryDirectory() as tmp:
        old_dir, old_t = cfg.WEIGHTS_DIR, cfg.DOWNLOAD_TIMEOUT_S
        cfg.WEIGHTS_DIR, cfg.DOWNLOAD_TIMEOUT_S = Path(tmp), 2
        try:
            try:
                model_loader.ensure_weights("m.pt", url="http://invalid.invalid/m.pt")
            except ModelLoadError as exc:
                assert "manually" in str(exc) and "Traceback" not in str(exc)
            else:
                raise AssertionError("expected ModelLoadError")
            assert not list(Path(tmp).glob("*.part"))
        finally:
            cfg.WEIGHTS_DIR, cfg.DOWNLOAD_TIMEOUT_S = old_dir, old_t
