import json
import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


class EmotionDetectionUnitTests(unittest.TestCase):
    def assert_dominant_emotion(self, statement, expected_emotion):
        scores = {emotion: 0.01 for emotion in EMOTIONS}
        scores[expected_emotion] = 0.9
        response = Mock(
            text=json.dumps({"emotionPredictions": [{"emotion": scores}]})
        )

        with patch(
            "emotion_detection.requests.post",
            return_value=response,
        ) as post:
            result = emotion_detector(statement)

        self.assertEqual(
            set(result), {*EMOTIONS, "dominant_emotion"}
        )
        self.assertEqual(result["dominant_emotion"], expected_emotion)
        self.assertEqual(
            post.call_args.kwargs["json"]["raw_document"]["text"], statement
        )

    def test_happy_statement_is_joy(self):
        self.assert_dominant_emotion("I am happy this happened", "joy")

    def test_angry_statement_is_anger(self):
        self.assert_dominant_emotion("I am really angry about this", "anger")

    def test_disgusting_statement_is_disgust(self):
        self.assert_dominant_emotion("I feel disgusted just hearing that", "disgust")

    def test_sad_statement_is_sadness(self):
        self.assert_dominant_emotion("I am very sad about this", "sadness")

    def test_fearful_statement_is_fear(self):
        self.assert_dominant_emotion("I am really afraid this will happen", "fear")


if __name__ == "__main__":
    unittest.main()
