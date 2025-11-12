"""
Utility functions for hand detection and image preprocessing
"""
import cv2
import numpy as np


def detect_hand(frame, background_subtractor=None):
    """
    Detect and isolate hand region from the frame using background subtraction
    and contour detection.
    
    Args:
        frame: Input BGR frame from webcam
        background_subtractor: Optional background subtractor (cv2.createBackgroundSubtractorMOG2())
    
    Returns:
        hand_roi: Isolated hand region (64x64 grayscale image)
        bbox: Bounding box coordinates (x, y, w, h) or None if no hand detected
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply threshold to create binary image
    # Using adaptive threshold for better handling of varying lighting
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Alternative: Use OTSU thresholding (works well with uniform backgrounds)
    # _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, None
    
    # Find the largest contour (assumed to be the hand)
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    
    # Filter out small contours (noise)
    if area < 5000:  # Minimum area threshold
        return None, None
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Extract hand region with some padding
    padding = 20
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(frame.shape[1], x + w + padding)
    y_end = min(frame.shape[0], y + h + padding)
    
    hand_roi = gray[y_start:y_end, x_start:x_end]
    
    # Resize to standard size (64x64) for model input
    if hand_roi.size > 0:
        hand_roi_resized = cv2.resize(hand_roi, (64, 64))
        return hand_roi_resized, (x_start, y_start, x_end - x_start, y_end - y_start)
    
    return None, None


def preprocess_image(image):
    """
    Preprocess image for model input.
    
    Args:
        image: Input image (grayscale, numpy array)
    
    Returns:
        processed_image: Normalized image ready for model input
    """
    # Ensure image is grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize to model input size (64x64)
    image = cv2.resize(image, (64, 64))
    
    # Normalize pixel values to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Add channel dimension for CNN (64, 64, 1)
    image = np.expand_dims(image, axis=-1)
    
    return image


def draw_hand_bbox(frame, bbox, label=None):
    """
    Draw bounding box around detected hand region.
    
    Args:
        frame: Input frame to draw on
        bbox: Bounding box (x, y, w, h)
        label: Optional label text to display
    
    Returns:
        frame: Frame with bounding box drawn
    """
    if bbox is None:
        return frame
    
    x, y, w, h = bbox
    
    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Draw label if provided
    if label:
        # Calculate text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2
        )
        
        # Draw label background
        cv2.rectangle(
            frame, 
            (x, y - text_height - 10), 
            (x + text_width, y), 
            (0, 255, 0), 
            -1
        )
        
        # Draw label text
        cv2.putText(
            frame, 
            label, 
            (x, y - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 0, 0), 
            2
        )
    
    return frame


def get_hand_region_alternative(frame):
    """
    Alternative method: Use skin color detection for hand isolation.
    This method uses HSV color space to detect skin-colored regions.
    
    Args:
        frame: Input BGR frame
    
    Returns:
        hand_roi: Isolated hand region (64x64 grayscale) or None
        bbox: Bounding box or None
    """
    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask for skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply morphological operations to remove noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, None
    
    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    
    if area < 5000:
        return None, None
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Extract and resize hand region
    padding = 20
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(frame.shape[1], x + w + padding)
    y_end = min(frame.shape[0], y + h + padding)
    
    hand_roi = cv2.cvtColor(frame[y_start:y_end, x_start:x_end], cv2.COLOR_BGR2GRAY)
    
    if hand_roi.size > 0:
        hand_roi_resized = cv2.resize(hand_roi, (64, 64))
        return hand_roi_resized, (x_start, y_start, x_end - x_start, y_end - y_start)
    
    return None, None


