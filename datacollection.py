import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
import os
from glob import glob

DATA_DIR = "data"
GESTURES = ["hello", "okay", "thank you"]
MAX_SAMPLES = 200
CAM_INDEX = 0
REQUIRE_FACE = False   

# Create folders for left & right hands
for gesture in GESTURES:
    for side in ("left", "right"):
        os.makedirs(os.path.join(DATA_DIR, f"{gesture}_{side}"), exist_ok=True)

# Hand detector (allow multiple hands)
detector = HandDetector(maxHands=6, detectionCon=0.7)

# Face detector (Haar cascade included with OpenCV)
face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_cascade_path)

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(3, 1280)
cap.set(4, 720)

currentGesture = None

print("Press 1 = hello")
print("Press 2 = okay")
print("Press 3 = thank you")
print("Press Q = quit\n")

def next_index_for_folder(folder):
    # Count only .npy files, return next index starting from 1
    files = glob(os.path.join(folder, "*.npy"))
    if not files:
        return 1
    # get highest numeric index if filenames are numeric
    try:
        indices = [int(os.path.splitext(os.path.basename(f))[0]) for f in files]
        return max(indices) + 1
    except ValueError:
        # fallback
        return len(files) + 1

while True:
    success, frame = cap.read()
    if not success:
        print("Camera read failed.")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    frame_center_x = w // 2

    # -- Face detection --
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                          minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE)

    face_bbox = (0, 0, 0, 0)  # default if no face
    face_present = False
    # Draw faces
    for (x, y, fw, fh) in faces:
        face_present = True
        face_bbox = (x, y, fw, fh)
        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (200, 50, 50), 2)
        cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (200, 50, 50), 2)

    # -- Hand detection (cvzone) --
    # findHands returns a list of hand dicts and draws on frame by default
    hands, frame = detector.findHands(frame, flipType=False)  # keep flipType False because we already flipped

    # Show current gesture and face status
    face_status = "Yes" if face_present else "No"
    cv2.putText(frame, f"Gesture: {currentGesture}  Face: {face_status}  Hands: {len(hands)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # If a gesture is selected and hands exist, save per-hand samples
    if currentGesture and hands:
        # If REQUIRE_FACE = True, skip saving when face not found
        if REQUIRE_FACE and not face_present:
            cv2.putText(frame, "Face required to save sample", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        else:
            # Process each detected hand
            for idx, hand in enumerate(hands, start=1):
                lmList = hand.get("lmList", None)
                if not lmList:
                    continue

                # Flatten landmarks (if z present it'll be included)
                lmArray = np.array(lmList).flatten()  # shape (21*2,) or (21*3,)

                # Append face bbox to the vector so each sample includes face info
                face_array = np.array(face_bbox, dtype=np.int32)  # [x, y, w, h]
                # Make sure dtype matches
                sample_array = np.concatenate([lmArray, face_array.astype(lmArray.dtype)])

                # Determine handType robustly
                handType = hand.get("type", None)  # usually 'Left' or 'Right'
                if handType:
                    handType = handType.lower()
                else:
                    # Fallback: decide from hand center position if 'type' missing
                    center = hand.get("center", None)
                    if center:
                        cx = int(center[0])
                        handType = "left" if cx < frame_center_x else "right"
                    else:
                        # ultimate fallback: alternate based on index
                        handType = "left" if (idx % 2 == 1) else "right"

                # Normalize to exactly "left" or "right"
                if handType not in ("left", "right"):
                    handType = "left" if "l" in handType else "right"

                folder_name = f"{currentGesture}_{handType}"
                folder = os.path.join(DATA_DIR, folder_name)
                os.makedirs(folder, exist_ok=True)

                sample_index = next_index_for_folder(folder)
                save_path = os.path.join(folder, f"{sample_index}.npy")

                # Save sample
                np.save(save_path, sample_array)

                # Visual feedback on screen (y_pos depends on index to avoid overlap)
                y_pos = 70 + (idx - 1) * 25
                cv2.putText(frame, f"Saved {folder_name}: {sample_index}", (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Draw small circle at detected center for debugging
                center = hand.get("center", None)
                if center:
                    cx, cy = int(center[0]), int(center[1])
                    cv2.circle(frame, (cx, cy), 6, (255, 0, 0), -1)
                    cv2.putText(frame, handType.upper(), (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 0, 0), 2)

    # Show instructions
    cv2.putText(frame, "Press 1/2/3 to select gesture  |  Press Q to quit", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

    cv2.imshow("Data Collection (Hands + Face)", frame)
    key = cv2.waitKey(1) & 0xFF

    # Switch gestures
    if key == ord('1'):
        currentGesture = "hello"
    elif key == ord('2'):
        currentGesture = "okay"
    elif key == ord('3'):
        currentGesture = "thank you"
    elif key in (ord('q'), ord('Q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
