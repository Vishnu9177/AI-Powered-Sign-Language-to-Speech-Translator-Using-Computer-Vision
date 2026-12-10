# Hand Sign Language Recognition

A real-time hand sign language recognition project built with **Python**, **OpenCV**, **MediaPipe Hands**, and a **Keras LSTM** neural network. It captures webcam frames, extracts 21-point 3D hand landmarks (63 features per frame) across 30-frame sequences, and classifies gestures in real time.

## Project Structure

- `collectiondata.py` — Webcam tool to capture hand gesture ROI images into `Image/<LETTER>/`
- `data.py` — Extracts MediaPipe hand keypoints from `Image/` and saves 30-frame `.npy` sequences into `MP_Data/`
- `function.py` — Shared MediaPipe detection, landmark drawing, keypoint extraction, and label loading helpers
- `trainmodel.py` — Trains the 3-layer LSTM + Dense Keras classifier on `MP_Data/` and exports `model.json`, `model.h5`, and `labels.json`
- `app.py` — Runs real-time webcam sign prediction using the trained LSTM model

## Setup

1. Create and activate a Python 3.11 virtual environment:
   ```bash
   python -m venv env
   # Windows:
   env\Scripts\activate
   # Linux/macOS:
   source env/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Collect Gesture Images (optional):**
   ```bash
   python collectiondata.py
   ```
   Place your hand inside the ROI box and press `a`–`z` to save images for the corresponding letter. Press `ESC` to quit.

2. **Extract Hand Keypoints:**
   ```bash
   python data.py
   ```

3. **Train the LSTM Model:**
   ```bash
   python trainmodel.py
   ```

4. **Run Real-Time Recognition:**
   ```bash
   python app.py
   ```
   Press `q` or `ESC` to close the webcam window.

---

Developed by **Rahul Dhar**  
B.Tech CSE | Vidya Jyothi Institute of Technology
