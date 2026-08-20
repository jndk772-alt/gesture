"""
GESTURECAM - WORKING VERSION
Uses MediaPipe for accurate hand detection
"""

import cv2
import mediapipe as mp
import numpy as np

print("=" * 60)
print("GESTURECAM - Accurate Hand Detection")
print("=" * 60)

# Initialize MediaPipe (correct way for newer versions)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
# Configure hand detection
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera!")
    exit()

print("✓ Camera opened")

def count_fingers(hand_landmarks):
    """
    Count how many fingers are raised
    """
    # Landmark indices
    thumb_tip = 4
    thumb_ip = 3
    index_tip = 8
    index_pip = 6
    middle_tip = 12
    middle_pip = 10
    ring_tip = 16
    ring_pip = 14
    pinky_tip = 20
    pinky_pip = 18
    
    count = 0
    
    # Thumb (special horizontal check)
    if hand_landmarks.landmark[thumb_tip].x > hand_landmarks.landmark[thumb_ip].x:
        count += 1
    
    # Index finger
    if hand_landmarks.landmark[index_tip].y < hand_landmarks.landmark[index_pip].y:
        count += 1
    
    # Middle finger
    if hand_landmarks.landmark[middle_tip].y < hand_landmarks.landmark[middle_pip].y:
        count += 1
    
    # Ring finger
    if hand_landmarks.landmark[ring_tip].y < hand_landmarks.landmark[ring_pip].y:
        count += 1
    
    # Pinky finger
    if hand_landmarks.landmark[pinky_tip].y < hand_landmarks.landmark[pinky_pip].y:
        count += 1
    
    return count

def get_gesture(count):
    """Return gesture name based on finger count"""
    gestures = {
        0: "FIST",
        1: "POINT",
        2: "PEACE",
        3: "THREE", 
        4: "FOUR",
        5: "PALM"
    }
    return gestures.get(count, "UNKNOWN")

print("\n✓ Ready! Show your hand to the camera")
print("Press 'q' to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame
    results = hands.process(rgb)
    
    finger_count = 0
    gesture_name = "NO HAND"
    
    # Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the hand skeleton
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )
            
            # Count fingers
            finger_count = count_fingers(hand_landmarks)
            gesture_name = get_gesture(finger_count)
            
            # Get wrist position for text
            h, w, _ = frame.shape
            wrist_x = int(hand_landmarks.landmark[0].x * w)
            wrist_y = int(hand_landmarks.landmark[0].y * h)
            
            # Show finger count near hand
            cv2.putText(frame, str(finger_count), (wrist_x - 20, wrist_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    
    # Display info
    cv2.putText(frame, f"Gesture: {gesture_name}", (10, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    # Show frame
    cv2.imshow('GestureCam - Accurate Hand Detection', frame)
    
    # Check for quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\n✓ Program ended")