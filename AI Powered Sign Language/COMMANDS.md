# Quick Command Reference

## 🚀 Essential Commands

### 1. Check Python Installation
```bash
py --version
```

### 2. Install Dependencies
```bash
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### 3. Collect Training Data
```bash
py collect_data.py
```
- Press letter keys (a-z) to capture images
- Press ESC to quit (or close window)

### 4. Train the Model
```bash
py train_model.py
```
- Wait 5-30 minutes for training
- Model saved to `models/sign_language_model.h5`

### 5. Run Recognition
```bash
py recognize.py
```
- Press 'q' to quit
- Press 's' to toggle speech
- Press 'c' to clear history

---

## 📁 Verify Installation

### Check if packages are installed
```bash
py -c "import cv2; import tensorflow; print('OK')"
```

### Check collected data
```bash
dir data
dir data\A
```

### Check trained model
```bash
dir models
```

---

## 🔧 Troubleshooting Commands

### Reinstall packages
```bash
py -m pip install --force-reinstall -r requirements.txt
```

### Check Python path
```bash
py -c "import sys; print(sys.executable)"
```

### Test webcam
```bash
py -c "import cv2; cap = cv2.VideoCapture(0); print('Webcam OK' if cap.isOpened() else 'Webcam Error'); cap.release()"
```

---

## 📝 Notes

- Use `py` command on Windows (not `python`)
- Use `py -m pip` instead of `pip` on Windows
- All commands run from project directory

