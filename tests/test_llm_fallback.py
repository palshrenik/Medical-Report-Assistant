import os
import unittest
from unittest.mock import MagicMock, patch

import src.generation.llm_client as llm_client


class TestLlmGroqFallback(unittest.TestCase):
    def setUp(self):
        llm_client.reset_primary_cooldown()
        llm_client._client = None
        llm_client._client_api_key = None

    def tearDown(self):
        llm_client.reset_primary_cooldown()
        llm_client._client = None
        llm_client._client_api_key = None

    def test_primary_gemini_succeeds_without_calling_groq(self):
        mock_response = MagicMock()
        mock_response.text = "Normal sinus rhythm [Source 1]."
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = mock_response

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key", "GROQ_API_KEY": "test-groq-key"}),
            patch.object(llm_client, "get_gemini_client", return_value=mock_gemini),
            patch.object(llm_client.httpx, "Client") as mock_httpx_client,
        ):
            result = llm_client.generate_response("Summarize my ECG report.")

        self.assertEqual(result, "Normal sinus rhythm [Source 1].")
        mock_gemini.models.generate_content.assert_called_once()
        mock_httpx_client.assert_not_called()

    def test_gemini_failure_falls_back_to_groq_and_sets_cooldown(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = RuntimeError("429 quota exceeded")

        mock_http_resp = MagicMock()
        mock_http_resp.json.return_value = {
            "choices": [{"message": {"content": "Groq fallback answer [Source 1]."}}]
        }
        mock_http_resp.raise_for_status.return_value = None

        mock_http_client = MagicMock()
        mock_http_client.__enter__.return_value = mock_http_client
        mock_http_client.post.return_value = mock_http_resp

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key", "GROQ_API_KEY": "gsk_test_123"}),
            patch.object(llm_client, "get_gemini_client", return_value=mock_gemini),
            patch.object(llm_client.httpx, "Client", return_value=mock_http_client),
        ):
            result = llm_client.generate_response("What are my findings?")

            self.assertEqual(result, "Groq fallback answer [Source 1].")
            mock_http_client.post.assert_called_once()
            call_args = mock_http_client.post.call_args
            self.assertEqual(call_args.args[0], llm_client.GROQ_API_URL)
            self.assertEqual(call_args.kwargs["headers"]["Authorization"], "Bearer gsk_test_123")
            self.assertEqual(call_args.kwargs["json"]["model"], llm_client.FALLBACK_MODEL)

            # During cooldown, Groq should be tried first without hitting Gemini again
            mock_gemini.models.generate_content.reset_mock()
            second_result = llm_client.generate_response("Follow-up question?")
            self.assertEqual(second_result, "Groq fallback answer [Source 1].")
            mock_gemini.models.generate_content.assert_not_called()

    def test_missing_gemini_key_still_uses_groq_fallback(self):
        mock_http_resp = MagicMock()
        mock_http_resp.json.return_value = {
            "choices": [{"message": {"content": "Answered via Groq."}}]
        }
        mock_http_resp.raise_for_status.return_value = None

        mock_http_client = MagicMock()
        mock_http_client.__enter__.return_value = mock_http_client
        mock_http_client.post.return_value = mock_http_resp

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": "gsk_test_456"}),
            patch.object(llm_client.httpx, "Client", return_value=mock_http_client),
        ):
            result = llm_client.generate_response("Hello?")

        self.assertEqual(result, "Answered via Groq.")

    def test_both_unavailable_returns_api_unavailable_message(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "your_gemini_api_key_here", "GROQ_API_KEY": "your_groq_api_key_here"},
        ):
            result = llm_client.generate_response("Hello?")

        self.assertEqual(result, llm_client.API_UNAVAILABLE_MESSAGE)

    def test_vision_ocr_uses_only_gemini_and_does_not_call_groq(self):
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.side_effect = RuntimeError("Gemini offline")

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key", "GROQ_API_KEY": "gsk_test_vision"}),
            patch.object(llm_client, "get_gemini_client", return_value=mock_gemini),
            patch.object(llm_client.httpx, "Client") as mock_httpx_client,
        ):
            text = llm_client.extract_text_from_image_bytes(b"fake-png-bytes", mime_type="image/png")

        self.assertIsNone(text)
        mock_httpx_client.assert_not_called()

    def test_vision_ocr_succeeds_with_gemini(self):
        mock_response = MagicMock()
        mock_response.text = "Findings: Normal chest radiograph."
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = mock_response

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}),
            patch.object(llm_client, "get_gemini_client", return_value=mock_gemini),
        ):
            text = llm_client.extract_text_from_image_bytes(b"fake-png-bytes", mime_type="image/png")

        self.assertEqual(text, "Findings: Normal chest radiograph.")

    def test_vision_ocr_tries_secondary_gemini_when_primary_in_cooldown(self):
        mock_response = MagicMock()
        mock_response.text = "HAEMOGLOBIN | 11.7 | gm/dl | 12.0-15.0"
        mock_gemini = MagicMock()
        mock_gemini.models.generate_content.return_value = mock_response

        llm_client._record_model_failure(llm_client.PRIMARY_PROVIDER, llm_client.PRIMARY_MODEL, 30)
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}),
            patch.object(llm_client, "get_gemini_client", return_value=mock_gemini),
        ):
            text = llm_client.extract_text_from_image_bytes(b"fake-jpeg-bytes", mime_type="image/jpeg")

        self.assertEqual(text, "HAEMOGLOBIN | 11.7 | gm/dl | 12.0-15.0")
        call_kwargs = mock_gemini.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], llm_client.GEMINI_SECONDARY_MODEL)


if __name__ == "__main__":
    unittest.main()
