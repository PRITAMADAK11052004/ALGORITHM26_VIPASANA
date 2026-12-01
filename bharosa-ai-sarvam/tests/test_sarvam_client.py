import json
import unittest
from unittest.mock import patch

from bharosa.sarvam_client import SarvamClient


class _FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


class SarvamClientTests(unittest.TestCase):
    @patch("bharosa.sarvam_client.urllib.request.urlopen")
    def test_generate_sends_subscription_key_and_returns_content(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(
            {"choices": [{"message": {"content": "Hello from Sarvam"}, "finish_reason": "stop"}]}
        )
        client = SarvamClient(
            api_key="sk-test-key",
            model="sarvam-105b",
            max_tokens=512,
            reasoning_effort="none",
        )

        result = client.generate("Say hello")

        self.assertEqual(result.text, "Hello from Sarvam")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.sarvam.ai/v1/chat/completions")
        self.assertEqual(request.get_header("Api-subscription-key"), "sk-test-key")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "sarvam-105b")
        self.assertIsNone(payload["reasoning_effort"])

    @patch("bharosa.sarvam_client.urllib.request.urlopen")
    def test_empty_response_raises(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(
            {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}
        )
        client = SarvamClient(api_key="sk-test-key", model="sarvam-105b")
        with self.assertRaisesRegex(RuntimeError, "empty answer"):
            client.generate("Say hello")

    def test_missing_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Sarvam API key is missing"):
            SarvamClient(api_key="", model="sarvam-105b")


if __name__ == "__main__":
    unittest.main()
