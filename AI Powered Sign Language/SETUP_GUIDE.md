# Complete Step-by-Step Setup Guide

## 🎯 Overview
This guide will walk you through setting up and running the AI Sign Language Recognition System from scratch.

## ⚡ Quick Summary (5 Steps)

1. **Check Python**: `py --version` (should show Python 3.8+)
2. **Install Packages**: `py -m pip install -r requirements.txt`
3. **Collect Data**: `py collect_data.py` (capture hand gesture images)
4. **Train Model**: `py train_model.py` (train AI model, takes 5-30 min)
5. **Run Recognition**: `py recognize.py` (real-time sign language recognition)

**Full detailed instructions below ↓**

---

## 📋 Prerequisites Check

Before you begin, make sure you have:

- ✅ **Windows 10/11** (or Linux/Mac)
- ✅ **Python 3.8 or higher** installed
- ✅ **Webcam/Camera** connected and working
- ✅ **Internet connection** (for downloading packages)
- ✅ **Good lighting** in your workspace

### Check if Python is Installed

Open PowerShell or Command Prompt and type:

```bash
py --version
```

**Expected output:** `Python 3.x.x` (any version 3.8 or higher)

**If you see an error:**
- Download Python from [python.org](https://www.python.org/downloads/)
- During installation, **check the box "Add Python to PATH"**
- Install and restart your terminal

---

## 🔧 STEP 1: Navigate to Project Directory

1. Open **PowerShell** or **Command Prompt**
2. Navigate to your project folder:

```bash
cd "C:\Users\Asus\OneDrive\Desktop\AI Powered Sign Language"
```

**Alternative:** Right-click in the project folder and select "Open in Terminal" or "Open PowerShell window here"

**Verify you're in the right place:**
```bash
dir
```

You should see files like: `collect_data.py`, `train_model.py`, `recognize.py`, `requirements.txt`

---

## 📦 STEP 2: Install Required Packages

### 2.1 Upgrade pip (Package Manager)

```bash
py -m pip install --upgrade pip
```

Wait for it to complete. You should see: `Successfully installed pip-x.x.x`

### 2.2 Install All Dependencies

Install all required packages:

```bash
py -m pip install -r requirements.txt
```

**What this does:** Downloads and installs:
- OpenCV (computer vision)
- TensorFlow (deep learning)
- NumPy, Pandas, Matplotlib (data processing)
- pyttsx3 (text-to-speech)
- Other supporting libraries

**Expected time:** 3-10 minutes (depends on internet speed)

**What you'll see:**
- Progress bars showing download/installation
- Some warnings about PATH (these are safe to ignore)
- "Successfully installed..." message at the end

**If you encounter errors:**
- Make sure you have internet connection
- Try: `py -m pip install --user -r requirements.txt`
- For Windows TTS issues, you may need: `py -m pip install pywin32`

### 2.3 Verify Installation

Check if packages are installed correctly:

```bash
py -c "import cv2; import tensorflow as tf; print('All packages installed successfully!')"
```

**Expected output:** `All packages installed successfully!`

---

## 📸 STEP 3: Collect Training Data

You need to collect images of your hand gestures for training.

### 3.1 Start Data Collection

```bash
py collect_data.py
```

A webcam window will open.

### 3.2 Capture Images for Each Letter

**How to use:**

1. **Press a letter key** (e.g., press 'a' for letter A)
   - You'll see: `Capturing: A (0 images)`
   
2. **Show the sign language gesture** for that letter
   - Keep your hand in the green bounding box
   - Make sure your hand is clearly visible
   - Use good lighting
   
3. **Wait for images to be captured**
   - Images are saved automatically every few frames
   - Aim for **100-200 images per letter**
   - Watch the counter: `Capturing: A (150 images)`
   
4. **Move to next letter:**
   - Press 'b' for letter B
   - Show gesture B
   - Repeat the process

**Tips:**
- ✅ Keep consistent lighting throughout
- ✅ Make sure hand fills most of the bounding box
- ✅ Move your hand slightly between captures for variety
- ✅ Capture different angles (slightly rotated positions)
- ✅ Use a plain background (contrast helps)

**Important letters to capture:**
- Start with A, B, C, D, E (5-10 letters minimum)
- Or capture all 26 letters (A-Z) for complete alphabet

**To quit:**
- Press ESC when done collecting data (or close the window)

### 3.3 Verify Data Collection

After collecting, check your data folder:

```bash
dir data
```

You should see folders like `A`, `B`, `C`, etc.

Check one folder:

```bash
dir data\A
```

You should see numbered image files like: `A_0001.jpg`, `A_0002.jpg`, etc.

**Minimum requirement:** At least 100 images per letter for decent accuracy.

---

## 🧠 STEP 4: Train the Model

Train the CNN (Convolutional Neural Network) on your collected data.

### 4.1 Start Training

```bash
py train_model.py
```

### 4.2 What Happens During Training

**Phase 1: Loading Data (1-2 minutes)**
- Script loads all images from `data/` folders
- Preprocesses images (resize, normalize)
- Splits into training (80%) and validation (20%) sets

**Expected output:**
```
Loading training data...
Loading 150 images for alphabet 'A'...
...
Total images loaded: 1500
```

**Phase 2: Model Creation (10-30 seconds)**
- Creates CNN architecture
- Shows model summary with layers

**Phase 3: Training (5-30 minutes)**
- Trains the model on your data
- Shows progress for each epoch (training cycle)

**What you'll see:**
```
Epoch 1/50
782/782 [==============================] - 45s 58ms/step - loss: 2.1456 - accuracy: 0.2456 - val_loss: 1.9234 - val_accuracy: 0.3421
...
```

**Key metrics to watch:**
- **accuracy**: Should increase (aim for >80%)
- **val_accuracy**: Validation accuracy (should increase)
- **loss**: Should decrease

### 4.3 Training Completion

When training finishes, you'll see:

```
Validation Accuracy: 85.23%
Training completed!
Best model saved to 'models/sign_language_model.h5'
```

**Files created:**
- `models/sign_language_model.h5` (trained model)
- `models/label_encoder.pkl` (letter mappings)
- `training_history.png` (accuracy/loss graphs)

**If training is slow:**
- Reduce batch size in `train_model.py` (change `BATCH_SIZE = 32` to `BATCH_SIZE = 16`)
- Use fewer images per letter (minimum 50-100)

**If accuracy is low (<60%):**
- Collect more training data
- Ensure good quality images with clear hand visibility
- Try different lighting conditions

---

## 🎥 STEP 5: Run Real-Time Recognition

Test your trained model with live webcam recognition.

### 5.1 Start Recognition

```bash
py recognize.py
```

A webcam window will open.

### 5.2 Using the Recognition System

**What you'll see:**
- Live webcam feed
- Green bounding box around detected hand
- Large letter display showing recognized gesture
- Confidence percentage

**How to use:**

1. **Show your hand gesture** in front of the camera
   - Keep hand within the green box
   - Wait 1-2 seconds for recognition

2. **Recognized letter appears:**
   - Shows on screen as large text
   - Audio will speak the letter when stable
   - Confidence percentage displayed

3. **Controls:**
   - **Press 'q'**: Quit the application
   - **Press 's'**: Toggle speech on/off
   - **Press 'c'**: Clear prediction history

### 5.3 Troubleshooting Recognition

**"No hand detected":**
- Improve lighting
- Move hand closer to camera
- Use plain background
- Ensure hand fills most of the frame

**Wrong predictions:**
- Retrain with more data
- Ensure hand gesture matches training data
- Try different hand positions

**Model not found error:**
- Make sure you completed Step 4 (training)
- Check if `models/sign_language_model.h5` exists

**No audio output:**
- Press 's' to enable speech
- Check system volume
- TTS engine may need additional setup (see QUICKSTART.md)

---

## 📊 STEP 6: Verify Everything Works

### Quick Test Checklist

- [ ] ✅ Packages installed successfully
- [ ] ✅ Data collected (check `data/` folder has images)
- [ ] ✅ Model trained (check `models/` folder has `.h5` file)
- [ ] ✅ Recognition works (webcam opens and shows predictions)

### Test with Simple Gesture

1. Run recognition: `py recognize.py`
2. Show the letter 'A' gesture (or your first trained letter)
3. Verify:
   - Hand is detected (green box appears)
   - Letter 'A' is displayed
   - Confidence > 60%
   - Audio speaks "A" (if enabled)

---

## 🔄 Common Workflow

**After initial setup, your daily workflow:**

1. **If you want to add more letters:**
   ```bash
   py collect_data.py  # Collect for new letters
   py train_model.py   # Retrain with all data
   ```

2. **If recognition accuracy is poor:**
   - Collect more training data
   - Retrain the model

3. **To use recognition:**
   ```bash
   py recognize.py
   ```

---

## 🆘 Troubleshooting Summary

| Problem | Solution |
|---------|----------|
| `pip not recognized` | Use `py -m pip` instead |
| `python not recognized` | Use `py` command instead |
| `Model not found` | Run `train_model.py` first |
| `No training data` | Run `collect_data.py` first |
| `Poor accuracy` | Collect more diverse training data |
| `Webcam not opening` | Close other camera apps, check permissions |
| `Out of memory` | Reduce batch size in `train_model.py` |

---

## 📁 Final Project Structure

After completing all steps, your folder should look like:

```
AI Powered Sign Language/
├── data/                          # Your training images
│   ├── A/                         # Images for letter A
│   │   ├── A_0001.jpg
│   │   ├── A_0002.jpg
│   │   └── ...
│   ├── B/                         # Images for letter B
│   └── ...
├── models/                        # Trained models
│   ├── sign_language_model.h5    # Your trained model
│   └── label_encoder.pkl          # Letter mappings
├── collect_data.py               # Data collection script
├── train_model.py                # Training script
├── recognize.py                  # Recognition script
├── utils.py                      # Utility functions
├── requirements.txt              # Package list
├── README.md                     # Main documentation
├── QUICKSTART.md                 # Quick reference
└── SETUP_GUIDE.md               # This file
```

---

## 🎉 Success Indicators

You've successfully set up the project when:

1. ✅ All packages install without errors
2. ✅ You can collect training images
3. ✅ Model training completes with >70% accuracy
4. ✅ Recognition shows correct letters for your gestures
5. ✅ Audio speaks the recognized letters

---

## 📚 Next Steps

- **Improve accuracy:** Collect more training data with varied lighting
- **Add more gestures:** Extend beyond A-Z to words
- **Customize:** Modify detection parameters in `utils.py`
- **Enhance model:** Adjust CNN architecture in `train_model.py`

---

## 💡 Tips for Best Results

1. **Data Quality Matters:**
   - Capture 150-200 images per letter
   - Use varied lighting conditions
   - Include different hand positions

2. **Training Tips:**
   - Let training run for at least 20-30 epochs
   - Monitor validation accuracy
   - Stop if validation accuracy plateaus

3. **Recognition Tips:**
   - Use consistent hand position as training
   - Ensure good lighting
   - Keep hand steady for 1-2 seconds

---

**Need more help?** Check `README.md` or `QUICKSTART.md` for additional information.

