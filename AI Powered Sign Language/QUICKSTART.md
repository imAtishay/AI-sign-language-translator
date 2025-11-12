# Quick Start Guide

## Prerequisites Check

Before starting, ensure you have:
- ✅ Python 3.8 or higher installed
- ✅ Webcam connected and working
- ✅ Good lighting in your workspace

## Step-by-Step Setup

### 1. Install Dependencies

Open a terminal/command prompt in the project directory and run:

**For Windows users (recommended):**
```bash
py -m pip install -r requirements.txt
```

**For Linux/Mac users or if `py` doesn't work:**
```bash
pip install -r requirements.txt
```

**Alternative for Windows (if `py` command not available):**
```bash
python -m pip install -r requirements.txt
```

**Note for Windows users:** If you encounter issues with `pyttsx3`, you may need to install:
```bash
py -m pip install pywin32
```

**Note for Linux users:** You may need to install:
```bash
sudo apt-get install espeak
```

### 2. Collect Training Data

This step captures images of your hand gestures for each letter (A-Z).

**Windows:**
```bash
py collect_data.py
```

**Linux/Mac or if `py` doesn't work:**
```bash
python collect_data.py
```

**Tips for data collection:**
- Press 'a' to start capturing images for letter A, then make the sign for 'A'
- Move your hand slightly between captures for variety
- Aim for 100-200 images per letter for good accuracy
- Ensure your hand is clearly visible against the background
- Use consistent lighting
- Press ESC when done (or close the window)

**Example workflow:**
1. Press 'a' → Make 'A' gesture → Wait for ~100 images
2. Press 'b' → Make 'B' gesture → Wait for ~100 images
3. Repeat for all letters you want to recognize

### 3. Train the Model

Train the CNN model on your collected data:

**Windows:**
```bash
py train_model.py
```

**Linux/Mac or if `py` doesn't work:**
```bash
python train_model.py
```

This will:
- Load all collected images
- Train a deep learning model
- Save the model to `models/sign_language_model.h5`
- Display training progress and accuracy

**Expected time:** 5-30 minutes depending on your hardware and data size.

### 4. Run Real-Time Recognition

Start the recognition system:

**Windows:**
```bash
py recognize.py
```

**Linux/Mac or if `py` doesn't work:**
```bash
python recognize.py
```

**Controls:**
- Make a sign language gesture in front of the camera
- The recognized letter will appear on screen
- Audio will speak the letter when it's stable
- Press 'q' to quit
- Press 's' to toggle speech on/off
- Press 'c' to clear prediction history

## Troubleshooting

### Installation Issues

- **"pip is not recognized"** (Windows):
  - Use `py -m pip` instead of `pip`
  - Example: `py -m pip install -r requirements.txt`
  - If `py` doesn't work, try `python -m pip install -r requirements.txt`

- **"python is not recognized"**:
  - Python may not be in your PATH
  - Use `py` command on Windows (Python Launcher)
  - Install Python from [python.org](https://www.python.org/downloads/) and check "Add Python to PATH" during installation

### Webcam Issues
- **"Could not open webcam"**: Close other applications using the camera
- **Camera not detected**: Check device manager/camera permissions

### Training Issues
- **"No training data found"**: Run `collect_data.py` first
- **Out of memory**: Reduce batch size in `train_model.py` (change `BATCH_SIZE = 32` to `BATCH_SIZE = 16`)

### Recognition Issues
- **Poor accuracy**: Collect more training data with varied lighting and hand positions
- **No predictions**: Ensure hand is clearly visible and well-lit
- **Model not found**: Make sure you've completed training step

### TTS (Text-to-Speech) Issues
- **No audio**: Install system dependencies (see Prerequisites)
- **Voice not working**: Check system audio settings

## Next Steps

- **Improve accuracy**: Collect more diverse training data
- **Add more gestures**: Create folders for words like "Hello", "Thank You" in the `data/` directory
- **Customize model**: Adjust CNN architecture in `train_model.py`
- **Adjust detection**: Modify hand detection parameters in `utils.py`

## File Structure After Setup

```
AI Powered Sign Language/
├── data/                    # Training images (created by collect_data.py)
│   ├── A/                  # Images for letter A
│   ├── B/                  # Images for letter B
│   └── ...
├── models/                  # Saved models (created by train_model.py)
│   ├── sign_language_model.h5
│   └── label_encoder.pkl
├── collect_data.py
├── train_model.py
├── recognize.py
├── utils.py
└── requirements.txt
```

## Need Help?

Check the main `README.md` for detailed documentation.


