import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize variables
brush_thickness = 15
eraser_thickness = 50

# Color palette (BGR format)
colors = [
    (255, 0, 255),    # Magenta
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (0, 255, 255),    # Yellow
    (128, 0, 128),    # Purple
]

current_color = colors[0]
drawing_mode = True  # True for drawing, False for erasing

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

# Create a blank canvas
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def is_finger_up(hand_landmarks, finger_tip_id, finger_pip_id):
    """Check if a finger is up"""
    return hand_landmarks.landmark[finger_tip_id].y < hand_landmarks.landmark[finger_pip_id].y

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=6
) as hands:
    
    prev_x, prev_y = 0, 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        # Create UI header
        header = np.zeros((100, w, 3), dtype=np.uint8)
        header[:] = (50, 50, 50)
        
        # Draw color palette
        color_btn_size = 80
        margin = 20
        
        for i, color in enumerate(colors):
            x1 = margin + i * (color_btn_size + margin)
            y1 = 10
            x2 = x1 + color_btn_size
            y2 = y1 + color_btn_size
            
            cv2.rectangle(header, (x1, y1), (x2, y2), color, -1)
            
            # Highlight selected color
            if color == current_color and drawing_mode:
                cv2.rectangle(header, (x1-5, y1-5), (x2+5, y2+5), (255, 255, 255), 3)
        
        # Draw eraser button
        eraser_x = margin + len(colors) * (color_btn_size + margin)
        cv2.rectangle(header, (eraser_x, 10), (eraser_x + color_btn_size, 90), (255, 255, 255), -1)
        cv2.putText(header, "Eraser", (eraser_x + 5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        if not drawing_mode:
            cv2.rectangle(header, (eraser_x-5, 5), (eraser_x + color_btn_size + 5, 95), (0, 255, 0), 3)
        
        # Clear button
        clear_x = w - color_btn_size - margin
        cv2.rectangle(header, (clear_x, 10), (clear_x + color_btn_size, 90), (200, 200, 200), -1)
        cv2.putText(header, "Clear", (clear_x + 10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Process hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get landmark positions
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append([int(lm.x * w), int(lm.y * h)])
                
                # Index finger tip (landmark 8) and PIP (landmark 6)
                index_tip = landmarks[8]
                index_pip = landmarks[6]
                
                # Middle finger tip (landmark 12) and PIP (landmark 10)
                middle_tip = landmarks[12]
                middle_pip = landmarks[10]
                
                # Check if index finger is up and middle finger is down (drawing gesture)
                index_up = is_finger_up(hand_landmarks, 8, 6)
                middle_up = is_finger_up(hand_landmarks, 12, 10)
                
                x, y = index_tip[0], index_tip[1]
                
                # Draw hand landmarks (semi-transparent)
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                                        mp_drawing.DrawingSpec(color=(0, 200, 0), thickness=2))
                
                # Check if finger is in header area (selecting color/eraser/clear)
                if y < 100:
                    # Check color buttons
                    for i, color in enumerate(colors):
                        x1 = margin + i * (color_btn_size + margin)
                        x2 = x1 + color_btn_size
                        if x1 < x < x2:
                            current_color = color
                            drawing_mode = True
                    
                    # Check eraser button
                    if eraser_x < x < eraser_x + color_btn_size:
                        drawing_mode = False
                    
                    # Check clear button
                    if clear_x < x < clear_x + color_btn_size:
                        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
                    
                    prev_x, prev_y = 0, 0
                
                # Drawing mode: only index finger up
                elif index_up and not middle_up:
                    # Draw cursor on frame
                    cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                    
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y
                    
                    if drawing_mode:
                        # Draw on canvas with current color
                        cv2.line(canvas, (prev_x, prev_y), (x, y), current_color, brush_thickness)
                        # Show preview on frame
                        cv2.line(frame, (prev_x, prev_y), (x, y), current_color, brush_thickness)
                    else:
                        # Eraser mode - draw black on canvas
                        cv2.circle(canvas, (x, y), eraser_thickness, (0, 0, 0), -1)
                        # Show eraser circle on frame
                        cv2.circle(frame, (x, y), eraser_thickness, (255, 255, 255), 2)
                    
                    prev_x, prev_y = x, y
                else:
                    prev_x, prev_y = 0, 0
        
        # Add header to frame
        frame[0:100, 0:w] = header
        
        # Create a mask from canvas (where canvas is not black)
        canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        
        # Extract the region from frame where we want to place the drawing
        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        
        # Extract the drawing from canvas
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        
        # Combine frame and canvas
        frame = cv2.add(frame_bg, canvas_fg)
        
        # Display instructions
        cv2.putText(frame, "Index finger UP: Draw | Index + Middle UP: Stop", 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Virtual AI Whiteboard', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()