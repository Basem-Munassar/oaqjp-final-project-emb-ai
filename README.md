# Final project

This project detects the emotions expressed in English text using the Watson NLP
Emotion Prediction service and provides a small Flask web interface.

The `EmotionDetection` Python package exports `emotion_detector`:

```python
from EmotionDetection import emotion_detector
```

## Run locally

1. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Start the Flask application:

   ```bash
   python server.py
   ```

3. Open http://localhost:5000 and enter text to analyze.

The application requires an internet connection to contact the Watson NLP
service.

## Run tests

```bash
python -m unittest discover -s tests -v
```
