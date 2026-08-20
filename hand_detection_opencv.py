"""
Simple Hand Detection using OpenCV only
No MediaPipe required - works immediately!
"""

import cv2
import numpy as np

print("=" * 50)
print("Simple Hand Detection Starting...")
print("=" * 50)

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera!")
    exit()

print("Camera opened successfully!")
print("\nInstructions:")
print("  - Move your hand in front of camera")
print("  - Colored contours will detect your hand")
print("  - Press 'q' to quit")
print("=" * 50)

def detect_hand(frame):
    """
    Detect hand using skin color detection
    Returns: frame with hand contours drawn
    """
    # Convert to HSV color space (better for skin detection)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    # You can adjust these values for your skin tone
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask for skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply blur to reduce noise
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find largest contour (assuming it's the hand)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Filter small areas
        if cv2.contourArea(largest_contour) > 5000:
            # Draw contour
            cv2.drawContours(frame, [largest_contour], -1, (0, 255, 0), 2)
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(largest_contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Calculate convex hull (for finger detection)
            hull = cv2.convexHull(largest_contour)
            cv2.drawContours(frame, [hull], -1, (0, 255, 255), 2)
            
            # Find convexity defects (gaps between fingers)
            hull_indices = cv2.convexHull(largest_contour, returnPoints=False)
            defects = cv2.convexityDefects(largest_contour, hull_indices)
            
            # Count fingers based on defects
            finger_count = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(largest_contour[s][0])
                    end = tuple(largest_contour[e][0])
                    far = tuple(largest_contour[f][0])
                    
                    # Calculate angle
                    a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                    b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                    c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c)) * 57
                    
                    # If angle < 90, it's a finger
                    if angle <= 90:
                        finger_count += 1
                        cv2.circle(frame, far, 4, (0, 0, 255), -1)
            
            # Add thumb (simplified)
            finger_count = min(finger_count + 1, 5)
            
            # Display finger count
            cv2.putText(frame, f"Fingers: {finger_count}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            return frame, finger_count
    
    return frame, 0

# Variables for FPS
import time
prev_time = 0
finger_count = 0

while True:
    success, frame = cap.read()
    
    if not success:
        print("Failed to grab frame")
        break
    
    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Detect hand
    frame, finger_count = detect_hand(frame)
    
    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
    prev_time = curr_time
    
    # Display info
    cv2.putText(frame, "Hand Detection (OpenCV)", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Show the frame
    cv2.imshow('Hand Detection - OpenCV', frame)
    
    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print(f"\nProgram ended. Last detected finger count: {finger_count}")