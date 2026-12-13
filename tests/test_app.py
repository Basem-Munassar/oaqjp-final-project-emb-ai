import json
import unittest
from unittest.mock import patch

import requests

import server as flask_app


EMOTIONS = {
    "anger": 0.1,
    "disgust": 0.05,
    "fear": 0.2,
    "joy": 0.6,
    "sadness": 0.05,
}


class EmotionDetectorRouteTests(unittest.TestCase):
    def setUp(self):
        flask_app.app.config["TESTING"] = True
        self.client = flask_app.app.test_client()

    def test_home_page_loads(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"NLP - Emotion Detection", response.data)

    def test_rejects_empty_text(self):
        detector_result = {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }
        with patch("server.emotion_detector", return_value=detector_result) as detector:
            response = self.client.get(
                "/emotionDetector", query_string={"textToAnalyze": ""}
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_data(as_text=True), "Invalid text! Please try again!"
        )
        detector.assert_called_once_with("")

    @patch("server.emotion_detector")
    def test_returns_scores_and_dominant_emotion(self, detector):
        detector.return_value = {**EMOTIONS, "dominant_emotion": "joy"}

        response = self.client.get(
            "/emotionDetector", query_string={"textToAnalyze": "I am glad & grateful"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"'joy': 0.6 and 'sadness': 0.05.", response.data)
        self.assertIn(b"The dominant emotion is joy.", response.data)
        detector.assert_called_once_with("I am glad & grateful")

    @patch("server.emotion_detector")
    def test_reports_invalid_service_response(self, detector):
        detector.side_effect = json.JSONDecodeError("Invalid JSON", "x", 0)

        response = self.client.get(
            "/emotionDetector", query_string={"textToAnalyze": "hello"}
        )

        self.assertEqual(response.status_code, 502)

    @patch("server.emotion_detector")
    def test_reports_service_unavailable(self, detector):
        detector.side_effect = requests.exceptions.Timeout()

        response = self.client.get(
            "/emotionDetector", query_string={"textToAnalyze": "hello"}
        )

        self.assertEqual(response.status_code, 502)


if __name__ == "__main__":
    unittest.main()
