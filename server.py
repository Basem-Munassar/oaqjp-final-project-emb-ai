"""Flask web server for the Watson emotion detection application."""

import json

from flask import Flask, render_template, request
import requests

from EmotionDetection import emotion_detector


app = Flask(__name__)


@app.get("/")
def home():
    """Render the emotion detection home page."""
    return render_template("index.html")


@app.get("/emotionDetector")
def detect_emotion():
    """Analyze the submitted text and return its emotion scores."""
    text_to_analyze = request.args.get("textToAnalyze", "").strip()

    try:
        result = emotion_detector(text_to_analyze)
    except requests.exceptions.RequestException:
        app.logger.exception("Watson emotion service request failed")
        return "The emotion service is temporarily unavailable. Please try again.", 502
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        app.logger.exception("Watson emotion service returned an invalid response")
        return "The emotion service returned an invalid response.", 502

    dominant_emotion = result["dominant_emotion"]
    if dominant_emotion is None:
        return "نص غير صالح! يرجى المحاولة مرة أخرى!", 400

    return (
        "For the given statement, the system response is "
        f"'anger': {result['anger']}, "
        f"'disgust': {result['disgust']}, "
        f"'fear': {result['fear']}, "
        f"'joy': {result['joy']} and "
        f"'sadness': {result['sadness']}. "
        f"The dominant emotion is {dominant_emotion}."
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
