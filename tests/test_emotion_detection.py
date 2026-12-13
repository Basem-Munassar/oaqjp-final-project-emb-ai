import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class EmotionDetectorTests(unittest.TestCase):
    @patch("emotion_detection.requests.post")
    def test_returns_scores_and_dominant_emotion(self, post):
        response_text = (
            '{"emotionPredictions": [{"emotion": {"anger": 0.1, "disgust": 0.05, '
            '"fear": 0.2, "joy": 0.6, "sadness": 0.05}}]}'
        )
        response = Mock()
        response.text = response_text
        post.return_value = response

        result = emotion_detector("I am glad.")

        self.assertEqual(
            result,
            {
                "anger": 0.1,
                "disgust": 0.05,
                "fear": 0.2,
                "joy": 0.6,
                "sadness": 0.05,
                "dominant_emotion": "joy",
            },
        )
        post.assert_called_once_with(
            url=(
                "https://sn-watson-emotion.labs.skills.network/v1/"
                "watson.runtime.nlp.v1/NlpService/EmotionPredict"
            ),
            headers={
                "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
            },
            json={"raw_document": {"text": "I am glad."}},
            timeout=10,
        )

    @patch("emotion_detection.requests.post")
    def test_required_phrase_has_joy_as_dominant_emotion(self, post):
        response = Mock()
        response.text = (
            '{"emotionPredictions": [{"emotion": {"anger": 0.01, "disgust": 0.01, '
            '"fear": 0.02, "joy": 0.9, "sadness": 0.06}}]}'
        )
        post.return_value = response
        phrase = "I am so happy that I am doing this"

        result = emotion_detector(phrase)

        self.assertEqual(result["dominant_emotion"], "joy")
        post.assert_called_once()
        self.assertEqual(
            post.call_args.kwargs["json"]["raw_document"]["text"], phrase
        )

    @patch("emotion_detection.requests.post")
    def test_packaging_phrase_has_anger_as_dominant_emotion(self, post):
        response = Mock()
        response.text = (
            '{"emotionPredictions": [{"emotion": {"anger": 0.8, "disgust": 0.05, '
            '"fear": 0.05, "joy": 0.02, "sadness": 0.12}}]}'
        )
        post.return_value = response
        phrase = "I hate working long hours"

        result = emotion_detector(phrase)

        self.assertEqual(result["dominant_emotion"], "anger")
        self.assertEqual(
            post.call_args.kwargs["json"]["raw_document"]["text"], phrase
        )

    @patch("emotion_detection.requests.post")
    def test_empty_predictions_return_none_scores(self, post):
        response = Mock()
        response.text = '{"emotionPredictions": []}'
        post.return_value = response

        result = emotion_detector("Unrecognized input")

        self.assertEqual(
            result,
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )

    @patch("emotion_detection.requests.post")
    def test_bad_request_returns_none_scores(self, post):
        response = Mock()
        response.status_code = 400
        response.text = "Request rejected"
        post.return_value = response

        result = emotion_detector("")

        self.assertEqual(
            result,
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )
        self.assertEqual(
            post.call_args.kwargs["json"]["raw_document"]["text"], ""
        )


if __name__ == "__main__":
    unittest.main()
