"""
Fast tests (no models) for the settings an administrator saves in the app.

    python -m unittest discover tests
"""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from rag.config import (
    Settings, clear_overrides, overrides_path, password_matches, read_overrides, save_overrides,
)


class SavedSettingsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.kb_dir = self.dir.name

    def tearDown(self):
        self.dir.cleanup()

    def test_nothing_saved_means_no_overrides(self):
        self.assertEqual(read_overrides(self.kb_dir), {})

    def test_saved_values_come_back_with_their_types(self):
        save_overrides(self.kb_dir, {"top_k": "7", "hybrid_search": "true", "llm_temperature": "0.3"})
        self.assertEqual(read_overrides(self.kb_dir), {"top_k": 7, "hybrid_search": True, "llm_temperature": 0.3})

    def test_saves_merge_with_earlier_ones(self):
        save_overrides(self.kb_dir, {"llm_model": "a"})
        save_overrides(self.kb_dir, {"top_k": 3})
        self.assertEqual(read_overrides(self.kb_dir), {"llm_model": "a", "top_k": 3})

    def test_overrides_apply_on_top_of_the_environment(self):
        save_overrides(self.kb_dir, {"confluence_url": "https://wiki.example.com/", "top_k": 9})
        settings = Settings().with_overrides(**read_overrides(self.kb_dir))
        self.assertEqual(settings.confluence_url, "https://wiki.example.com")  # trailing slash dropped
        self.assertEqual(settings.top_k, 9)

    def test_only_editable_settings_can_be_saved(self):
        with self.assertRaises(ValueError):
            save_overrides(self.kb_dir, {"kb_dir": "/elsewhere"})
        with self.assertRaises(ValueError):
            save_overrides(self.kb_dir, {"admin_password": "x"})

    def test_unknown_keys_in_the_file_are_ignored(self):
        overrides_path(self.kb_dir).write_text(json.dumps({"admin_password": "x", "top_k": 4}), encoding="utf-8")
        self.assertEqual(read_overrides(self.kb_dir), {"top_k": 4})

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_file_with_tokens_is_private(self):
        save_overrides(self.kb_dir, {"confluence_token": "secret"})
        mode = stat.S_IMODE(Path(overrides_path(self.kb_dir)).stat().st_mode)
        self.assertEqual(mode, 0o600)

    def test_clear_goes_back_to_the_environment(self):
        save_overrides(self.kb_dir, {"top_k": 2})
        clear_overrides(self.kb_dir)
        self.assertEqual(read_overrides(self.kb_dir), {})

    def test_secrets_are_not_in_the_settings_repr(self):
        settings = Settings().with_overrides(confluence_token="tok-123", llm_api_key="key-456",
                                             admin_password="pw-789")
        text = repr(settings)
        for secret in ("tok-123", "key-456", "pw-789"):
            self.assertNotIn(secret, text)


class PasswordTest(unittest.TestCase):
    def test_matches_only_the_exact_password(self):
        self.assertTrue(password_matches("s3cret", "s3cret"))
        self.assertFalse(password_matches("s3cre", "s3cret"))
        self.assertFalse(password_matches("S3CRET", "s3cret"))

    def test_empty_password_never_matches(self):
        self.assertFalse(password_matches("", ""))
        self.assertFalse(password_matches("anything", ""))


if __name__ == "__main__":
    unittest.main()
