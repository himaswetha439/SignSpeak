# AI Powered Sign Language to Speech Converter

A beginner-friendly prototype that uses a webcam to detect hand landmarks, recognizes a few simple gestures with rules, converts them to text, and optionally speaks the result.

## Features
- Webcam hand tracking using MediaPipe
- OpenCV video processing
- Basic gesture-to-text recognition
- Text-to-speech using pyttsx3
- Streamlit user interface

## Recognized starter gestures
- Open hand -> Hello
- Fist -> Yes
- Thumbs up -> Good
- Thumbs down -> No
- Peace -> Thank you
- Point -> You

These are demonstration mappings, not a complete sign-language system. Sign languages have grammar and regional variation. For a serious project, train a classifier using a labeled sign-language dataset.

## Windows setup

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit page shown in the terminal and allow camera access.

## Project structure

```text
ai-sign-language-to-speech/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── run.bat
```

## Next upgrade
Collect landmark data for 20-50 signs, train a Random Forest/SVM/MLP classifier, save it as a model file, and replace the rule-based `classify_landmarks()` function.
