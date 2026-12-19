import tempfile
from pathlib import Path

from config import settings
from core.utils.cache.manager import CacheType, cache_manager

_TEST_TMP_DIR = Path(tempfile.gettempdir()) / "xiaozhi_stackchan_tests"
_TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)


def init_test_config():
    settings.config_file_valid = True
    if cache_manager.get(CacheType.CONFIG, "main_config") is None:
        cache_manager.set(
            CacheType.CONFIG,
            "main_config",
            {
                "log": {
                    "log_level": "INFO",
                    "log_dir": str(_TEST_TMP_DIR),
                    "log_file": "test_server.log",
                    "data_dir": str(_TEST_TMP_DIR),
                }
            },
        )


init_test_config()
