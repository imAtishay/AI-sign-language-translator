"""
Data Collection Script for Sign Language Recognition System
Captures images from webcam for each alphabet gesture (A-Z)
"""
import cv2
import os
import numpy as np
from utils import detect_hand


def create_directories():
    """
    Create directories for storing training data for each alphabet (A-Z)
    """
    data_dir = "data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    # Create folder for each alphabet
    alphabets = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
    for alphabet in alphabets:
        alphabet_dir = os.path.join(data_dir, alphabet)
        if not os.path.exists(alphabet_dir):
            os.makedirs(alphabet_dir)
    
    print("Directories created successfully!")
    return alphabets


def collect_data():
    """
    Main function to collect training images from webcam
    """
    # Create necessary directories
    alphabets = create_directories()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    current_alphabet = None
    image_count = {alphabet: 0 for alphabet in alphabets}
    
    print("\n" + "="*60)
    print("SIGN LANGUAGE DATA COLLECTION")
    print("="*60)
    print("\nInstructions:")
    print("- Press 'a' to 'z' keys to start capturing images for that alphabet")
    print("- Make the corresponding sign language gesture")
    print("- Images will be saved automatically")
    print("- Press ESC to quit (or close the window)")
    print("\nTip: Ensure good lighting and clear hand visibility!")
    print("="*60 + "\n")
    
    frame_skip = 2  # Save every nth frame to avoid duplicates
    frame_counter = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect hand region
        hand_roi, bbox = detect_hand(frame)
        
        # Draw instructions on frame
        cv2.putText(
            frame, 
            "Press 'a-z' to capture, ESC to quit", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (255, 255, 255), 
            2
        )
        
        # Display current alphabet being captured
        if current_alphabet:
            cv2.putText(
                frame, 
                f"Capturing: {current_alphabet} ({image_count[current_alphabet]} images)", 
                (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (0, 255, 0), 
                2
            )
        
        # Draw hand bounding box
        if bbox:
            frame = cv2.rectangle(
                frame, 
                (bbox[0], bbox[1]), 
                (bbox[0] + bbox[2], bbox[1] + bbox[3]), 
                (0, 255, 0), 
                2
            )
        
        # Display frame
        cv2.imshow('Data Collection - Sign Language', frame)
        
        # Save image if capturing for current alphabet
        if current_alphabet and hand_roi is not None:
            frame_counter += 1
            if frame_counter % frame_skip == 0:
                # Save hand ROI image
                alphabet_dir = os.path.join("data", current_alphabet)
                image_path = os.path.join(
                    alphabet_dir, 
                    f"{current_alphabet}_{image_count[current_alphabet]:04d}.jpg"
                )
                cv2.imwrite(image_path, hand_roi)
                image_count[current_alphabet] += 1
                
                # Visual feedback
                print(f"Saved: {image_path} (Total: {image_count[current_alphabet]} images)")
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        # ESC key (27) or 'q' when not capturing to quit
        if key == 27:  # ESC key
            break
        elif key >= ord('a') and key <= ord('z'):
            current_alphabet = chr(key).upper()  # Convert to uppercase to match dictionary keys
            print(f"\nStarted capturing for alphabet: {current_alphabet}")
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n" + "="*60)
    print("DATA COLLECTION SUMMARY")
    print("="*60)
    total_images = 0
    for alphabet in alphabets:
        count = image_count[alphabet]
        total_images += count
        if count > 0:
            print(f"{alphabet}: {count} images")
    print(f"\nTotal images collected: {total_images}")
    print("="*60)
    print("\nNext step: Run 'py train_model.py' to train the model")


if __name__ == "__main__":
    collect_data()


