"""
Real-time Sign Language Recognition System
Uses trained CNN model to classify hand gestures from webcam input
"""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pyttsx3
import os
import pickle
from utils import detect_hand, preprocess_image, draw_hand_bbox
from collections import deque


class SignLanguageRecognizer:
    """
    Main class for real-time sign language recognition
    """
    
    def __init__(self, model_path='models/sign_language_model.h5', 
                 label_encoder_path='models/label_encoder.pkl'):
        """
        Initialize the recognizer with trained model and label encoder.
        
        Args:
            model_path: Path to saved Keras model (.h5 file)
            label_encoder_path: Path to saved label encoder (.pkl file)
        """
        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        self.model = None
        self.label_encoder = None
        self.tts_engine = None
        
        # Queue to store recent predictions for smoothing
        self.prediction_queue = deque(maxlen=10)
        
        # Load model and label encoder
        self.load_model()
        
        # Initialize text-to-speech engine
        self.init_tts()
    
    def load_model(self):
        """
        Load trained model and label encoder from disk
        """
        # Check if model file exists
        if not os.path.exists(self.model_path):
            print(f"Error: Model file not found at {self.model_path}")
            print("Please train the model first by running 'python train_model.py'")
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Check if label encoder exists
        if not os.path.exists(self.label_encoder_path):
            print(f"Error: Label encoder file not found at {self.label_encoder_path}")
            raise FileNotFoundError(f"Label encoder file not found: {self.label_encoder_path}")
        
        print(f"Loading model from {self.model_path}...")
        self.model = keras.models.load_model(self.model_path)
        print("Model loaded successfully!")
        
        print(f"Loading label encoder from {self.label_encoder_path}...")
        with open(self.label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print("Label encoder loaded successfully!")
    
    def init_tts(self):
        """
        Initialize text-to-speech engine
        """
        try:
            self.tts_engine = pyttsx3.init()
            # Set speech rate (words per minute)
            self.tts_engine.setProperty('rate', 150)
            # Set voice (0 for male, 1 for female if available)
            voices = self.tts_engine.getProperty('voices')
            if len(voices) > 0:
                self.tts_engine.setProperty('voice', voices[0].id)
            print("Text-to-speech engine initialized!")
        except Exception as e:
            print(f"Warning: Could not initialize TTS engine: {e}")
            print("Audio output will be disabled.")
            self.tts_engine = None
    
    def predict(self, image):
        """
        Predict gesture from preprocessed image.
        
        Args:
            image: Preprocessed image (64x64 grayscale with channel dimension)
        
        Returns:
            predicted_letter: Predicted alphabet (A-Z)
            confidence: Prediction confidence score
        """
        # Ensure correct shape: (1, 64, 64, 1) for batch prediction
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Decode label
        predicted_letter = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        return predicted_letter, confidence
    
    def predict_with_smoothing(self, image):
        """
        Predict with temporal smoothing using prediction queue.
        This reduces flickering by averaging recent predictions.
        
        Args:
            image: Preprocessed image
        
        Returns:
            predicted_letter: Most common prediction from recent frames
            confidence: Average confidence
        """
        letter, confidence = self.predict(image)
        
        # Add to queue
        self.prediction_queue.append(letter)
        
        # Get most common prediction from queue (mode)
        if len(self.prediction_queue) > 0:
            from collections import Counter
            most_common = Counter(self.prediction_queue).most_common(1)[0]
            smoothed_letter = most_common[0]
            smoothed_confidence = most_common[1] / len(self.prediction_queue)
            
            return smoothed_letter, smoothed_confidence
        
        return letter, confidence
    
    def speak(self, text):
        """
        Convert text to speech.
        
        Args:
            text: Text to speak
        """
        if self.tts_engine is not None:
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"TTS Error: {e}")
    
    def recognize_realtime(self):
        """
        Main function for real-time recognition from webcam
        """
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        # Set webcam resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Variables for tracking spoken letters (to avoid repetitive speech)
        last_spoken_letter = None
        letter_stable_count = 0
        STABLE_THRESHOLD = 15  # Number of frames a letter must be stable before speaking
        
        print("\n" + "="*60)
        print("REAL-TIME SIGN LANGUAGE RECOGNITION")
        print("="*60)
        print("\nInstructions:")
        print("- Show your hand gesture to the webcam")
        print("- Recognized letter will appear on screen")
        print("- Audio will speak the letter when stable")
        print("- Press 'q' to quit")
        print("- Press 's' to toggle speech on/off")
        print("- Press 'c' to clear prediction history")
        print("="*60 + "\n")
        
        speech_enabled = True
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect hand region
            hand_roi, bbox = detect_hand(frame)
            
            predicted_letter = None
            confidence = 0.0
            
            # Make prediction if hand is detected
            if hand_roi is not None:
                # Preprocess hand ROI
                processed_image = preprocess_image(hand_roi)
                
                # Predict with smoothing
                predicted_letter, confidence = self.predict_with_smoothing(processed_image)
                
                # Draw bounding box and label
                frame = draw_hand_bbox(frame, bbox, 
                                     f"{predicted_letter} ({confidence*100:.1f}%)")
            else:
                # No hand detected
                cv2.putText(
                    frame, 
                    "No hand detected", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, 
                    (0, 0, 255), 
                    2
                )
            
            # Display predicted letter prominently
            if predicted_letter:
                # Large text display
                text_size = cv2.getTextSize(
                    predicted_letter, 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    3, 
                    5
                )[0]
                
                text_x = (frame.shape[1] - text_size[0]) // 2
                text_y = 100
                
                # Draw text background
                cv2.rectangle(
                    frame,
                    (text_x - 20, text_y - 80),
                    (text_x + text_size[0] + 20, text_y + 20),
                    (0, 0, 0),
                    -1
                )
                
                # Draw predicted letter
                cv2.putText(
                    frame,
                    predicted_letter,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    3,
                    (0, 255, 0),
                    5
                )
                
                # Display confidence
                confidence_text = f"Confidence: {confidence*100:.1f}%"
                cv2.putText(
                    frame,
                    confidence_text,
                    (10, frame.shape[0] - 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                
                # Speech output logic (only speak when letter is stable)
                if speech_enabled:
                    if predicted_letter == last_spoken_letter:
                        letter_stable_count += 1
                    else:
                        letter_stable_count = 0
                    
                    if letter_stable_count >= STABLE_THRESHOLD and predicted_letter != last_spoken_letter:
                        self.speak(predicted_letter)
                        last_spoken_letter = predicted_letter
                        letter_stable_count = 0
            
            # Display speech status
            speech_status = "Speech: ON" if speech_enabled else "Speech: OFF"
            cv2.putText(
                frame,
                speech_status,
                (10, frame.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Display instructions
            cv2.putText(
                frame,
                "Press 'q' to quit | 's' to toggle speech | 'c' to clear",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
            
            # Show frame
            cv2.imshow('Sign Language Recognition', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                speech_enabled = not speech_enabled
                print(f"Speech {'enabled' if speech_enabled else 'disabled'}")
            elif key == ord('c'):
                self.prediction_queue.clear()
                last_spoken_letter = None
                letter_stable_count = 0
                print("Prediction history cleared")
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        print("\nRecognition stopped. Thank you for using the system!")


def main():
    """
    Main entry point
    """
    try:
        # Suppress TensorFlow warnings
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        
        # Create recognizer instance
        recognizer = SignLanguageRecognizer()
        
        # Start real-time recognition
        recognizer.recognize_realtime()
    
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease ensure you have:")
        print("1. Collected training data (run 'python collect_data.py')")
        print("2. Trained the model (run 'python train_model.py')")
    except KeyboardInterrupt:
        print("\n\nRecognition interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


