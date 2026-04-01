import contextlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import requests

_REPO_ROOT = Path(__file__).resolve().parents[5]
_PYTHON_ROOT = _REPO_ROOT / "sglang" / "python"
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_SMALL_MOE_MODEL_NAME_FOR_TEST_CHAT,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

NON_MOE_MODEL = os.getenv(
    "SGLANG_OOT_TEST_MODEL", DEFAULT_SMALL_MODEL_NAME_FOR_TEST
)
MOE_MODEL = os.getenv(
    "SGLANG_OOT_TEST_MOE_MODEL", DEFAULT_SMALL_MOE_MODEL_NAME_FOR_TEST_CHAT
)

_OOT_ENV_KEYS = (
    "SGLANG_OOT_ENABLED",
    "SGLANG_OOT_WHITELIST",
    "SGLANG_OOT_BLACKLIST",
    "SGLANG_OOT_PREFER",
    "SGLANG_OOT_PER_OP",
    "SGLANG_OOT_STRICT",
    "SGLANG_OOT_DISPATCH_DEBUG",
    "SGLANG_OOT_ALLOW_VENDORS",
    "SGLANG_OOT_DENY_VENDORS",
)


class TestOOTInference(CustomTestCase):
    base_url = DEFAULT_URL_FOR_TEST

    @staticmethod
    def _generate(base_url: str, prompt: str, max_new_tokens: int = 16) -> str:
        response = requests.post(
            f"{base_url}/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "top_p": 1.0,
                    "max_new_tokens": max_new_tokens,
                },
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["text"]

    @contextlib.contextmanager
    def _launch_server(self, model: str, env_overrides=None, other_args=None):
        env = os.environ.copy()
        for key in _OOT_ENV_KEYS:
            env.pop(key, None)
        if env_overrides:
            for key, value in env_overrides.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value

        other_args = list(other_args or [])

        stdout_file = tempfile.NamedTemporaryFile(
            mode="w+", suffix=".oot.stdout.log", delete=False
        )
        stderr_file = tempfile.NamedTemporaryFile(
            mode="w+", suffix=".oot.stderr.log", delete=False
        )
        process = None
        try:
            process = popen_launch_server(
                model,
                self.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                env=env,
                other_args=other_args,
                return_stdout_stderr=(stdout_file, stderr_file),
            )
            yield process, stdout_file.name, stderr_file.name
        finally:
            if process is not None:
                kill_process_tree(process.pid)
            stdout_file.close()
            stderr_file.close()

    @staticmethod
    def _read_log(path: str) -> str:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()

    @staticmethod
    def _cleanup_logs(*paths: str) -> None:
        for path in paths:
            if path and os.path.exists(path):
                os.unlink(path)

    def _assert_text_approximately_equal(self, actual: str, expected: str) -> None:
        self.assertTrue(expected.strip())
        self.assertTrue(actual.strip())
        self.assertEqual(actual.split()[:8], expected.split()[:8])
        self.assertLessEqual(abs(len(actual) - len(expected)), 8)

    def test_phase1_oot_inference_matches_native(self):
        prompt = "Repeat the word hello exactly three times separated by spaces."

        with self._launch_server(NON_MOE_MODEL) as _native:
            native_text = self._generate(self.base_url, prompt)

        with self._launch_server(
            NON_MOE_MODEL,
            env_overrides={
                "SGLANG_OOT_ENABLED": "1",
                "SGLANG_OOT_WHITELIST": "silu_and_mul,rms_norm,rotary_embedding",
                "SGLANG_OOT_STRICT": "1",
                "SGLANG_OOT_DISPATCH_DEBUG": "1",
                "USE_FLAGGEMS": "1",
            },
        ) as (_oot_proc, stdout_path, stderr_path):
            oot_text = self._generate(self.base_url, prompt)

        self.assertTrue(native_text.strip())
        self.assertEqual(oot_text, native_text)

        logs = self._read_log(stdout_path) + self._read_log(stderr_path)
        self.assertIn("[SGLANG_OOT] call op=", logs)
        self._cleanup_logs(stdout_path, stderr_path)

    def test_phase2_oot_moe_inference_matches_native(self):
        prompt = "Write a very short greeting to Paris."

        with self._launch_server(MOE_MODEL) as _native:
            native_text = self._generate(self.base_url, prompt)

        with self._launch_server(
            MOE_MODEL,
            env_overrides={
                "SGLANG_OOT_ENABLED": "1",
                "SGLANG_OOT_WHITELIST": "fused_moe,unquantized_fused_moe_method",
                "SGLANG_OOT_STRICT": "1",
                "SGLANG_OOT_DISPATCH_DEBUG": "1",
                "USE_FLAGGEMS": "1",
            },
        ) as (_oot_proc, _stdout_path, _stderr_path):
            oot_text = self._generate(self.base_url, prompt)

        self._assert_text_approximately_equal(oot_text, native_text)
        self._cleanup_logs(_stdout_path, _stderr_path)


if __name__ == "__main__":
    unittest.main()
