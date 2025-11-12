# AI Sign Language Recognition System

A real-time sign language recognition system that uses computer vision and deep learning to classify hand gestures from webcam input.

## Features

- 🎥 Real-time webcam video capture
- ✋ Hand detection and isolation
- 🧠 CNN-based gesture classification (A-Z alphabets)
- 📝 Text display of recognized gestures
- 🔊 Text-to-speech output
- 💾 Model training and persistence

## Prerequisites

- Python 3.8 or higher
- Webcam/Camera
- Sufficient lighting for hand detection

## Installation

**📘 For detailed step-by-step setup instructions, see [SETUP_GUIDE.md](SETUP_GUIDE.md)**

**Quick Install:**

1. Clone or download this repository
2. Install required packages:

**Windows:**
```bash
py -m pip install -r requirements.txt
```

**Linux/Mac:**
```bash
pip install -r requirements.txt
```

## Project Structure

```
AI Powered Sign Language/
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── collect_data.py          # Script to collect training images
├── train_model.py           # CNN model training script
├── recognize.py             # Real-time recognition script
├── utils.py                 # Utility functions
└── models/                  # Saved models directory (created automatically)
└── data/                    # Training data directory (created automatically)
    ├── A/                   # Images for gesture 'A'
    ├── B/                   # Images for gesture 'B'
    └── ...
```

## Usage

### Step 1: Collect Training Data

Run the data collection script to capture images for each gesture:

**Windows:**
```bash
py collect_data.py
```

**Linux/Mac:**
```bash
python collect_data.py
```

- Press keys 'a' to 'z' to capture images for each alphabet gesture
- Press 'q' to quit
- Ensure good lighting and clear hand visibility
- Capture 100-200 images per gesture for best results

### Step 2: Train the Model

Train the CNN model on your collected data:

**Windows:**
```bash
py train_model.py
```

**Linux/Mac:**
```bash
python train_model.py
```

This will:
- Load and preprocess all training images
- Create and train a CNN model
- Save the trained model as `models/sign_language_model.h5`
- Display training accuracy and loss plots

### Step 3: Real-time Recognition

Run the recognition script for live sign language detection:

**Windows:**
```bash
py recognize.py
```

**Linux/Mac:**
```bash
python recognize.py
```

Controls:
- The webcam window will open showing your hand
- Recognized gestures will appear as text on the screen
- Audio output will speak the recognized letters
- Press 'q' to quit

## Model Architecture

The CNN model consists of:
- Input layer: 64x64 grayscale images
- Convolutional layers with ReLU activation
- MaxPooling layers for dimensionality reduction
- Dropout layers to prevent overfitting
- Dense layers for classification
- Output layer: 26 neurons (A-Z)

## Customization

- Modify `IMG_SIZE` in `train_model.py` to change input image size
- Adjust `BATCH_SIZE` and `EPOCHS` for training parameters
- Add more gestures by creating new folders in `data/` directory

## Troubleshooting

- **Webcam not detected**: Check camera permissions and ensure no other application is using it
- **Poor recognition accuracy**: Collect more training data with varied lighting and hand positions
- **Model not found**: Ensure you've trained the model before running recognition

## License

This project is open source and available for educational purposes.


