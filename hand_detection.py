"""
GestureCam - Hand Detection & Finger Counting
Copy this entire code and save as hand_detection.py
"""

import cv2
import mediapipe as mp

print("=" * 50)
print("GestureCam - Hand Detection Starting...")
print("=" * 50)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera!")
    print("Check if:")
    print("  1. Webcam is connected")
    print("  2. No other app is using the camera")
    exit()

print("Camera opened successfully!")
print("\nInstructions:")
print("  - Show your hand to the camera")
print("  - Green dots and lines will appear on your hand")
print("  - Press 'q' to quit")
print("  - Press 's' to take screenshot")
print("=" * 50)

def count_fingers(landmarks, h, w):
    """
    Count how many fingers are raised
    Returns: number of fingers (0-5)
    """
    # Landmark indices for finger tips and middle joints
    finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
    finger_pips = [3, 6, 10, 14, 18]  # Middle joints
    
    count = 0
    
    # Thumb (special case - horizontal check)
    thumb_tip_x = landmarks[finger_tips[0]][0]
    thumb_pip_x = landmarks[finger_pips[0]][0]
    if thumb_tip_x > thumb_pip_x:
        count += 1
    
    # Other fingers (vertical check - tip higher than middle joint)
    for i in range(1, 5):
        tip_y = landmarks[finger_tips[i]][1]
        pip_y = landmarks[finger_pips[i]][1]
        if tip_y < pip_y:  # Tip is above middle joint
            count += 1
    
    return count

# For smooth FPS calculation
import time
prev_time = 0

while True:
    # Read frame from camera
    success, frame = cap.read()
    
    if not success:
        print("Failed to grab frame")
        break
    
    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    # Convert BGR to RGB (MediaPipe needs RGB)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame
    results = hands.process(rgb)
    
    finger_count = 0
    
    # Draw hand landmarks if detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the hand connections
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Get landmark coordinates as pixels
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append((int(lm.x * w), int(lm.y * h)))
            
            # Count fingers
            finger_count = count_fingers(landmarks, h, w)
            
            # Draw circles on finger tips
            finger_tips = [4, 8, 12, 16, 20]
            colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0)]
            for i, tip_idx in enumerate(finger_tips):
                if tip_idx < len(landmarks):
                    x, y = landmarks[tip_idx]
                    cv2.circle(frame, (x, y), 8, colors[i % len(colors)], -1)
            
            # Show finger count near the hand
            wrist_x = landmarks[0][0]
            wrist_y = landmarks[0][1]
            cv2.putText(frame, f"{finger_count} fingers", (wrist_x - 20, wrist_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
    prev_time = curr_time
    
    # Display information on screen
    cv2.putText(frame, f"GestureCam", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    cv2.putText(frame, "Press 'q' to quit | 's' for screenshot", (10, h - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Show the frame
    cv2.imshow('GestureCam - Hand Detection', frame)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\nQuitting...")
        break
    elif key == ord('s'):
        # Take screenshot
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.png"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved as {filename}")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("GestureCam closed. Thanks for using!")