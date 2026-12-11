import os
from pathlib import Path
import unittest
from unittest import mock

from src.incubator_assistant.providers.deepseek import DeepSeekOpportunityAnalyst


class DeepSeekProviderTests(unittest.TestCase):
    def test_requires_local_api_key(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("src.incubator_assistant.providers.deepseek.load_local_env"):
                with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                    DeepSeekOpportunityAnalyst()

    def test_allows_explicit_key_without_network_request(self) -> None:
        analyst = DeepSeekOpportunityAnalyst(api_key="test-key")
        self.assertEqual(analyst.model, "deepseek-flash")

    def test_project_env_file_is_ignored_by_git(self) -> None:
        ignored = Path(__file__).parents[1] / ".gitignore"
        self.assertIn(".env", ignored.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
