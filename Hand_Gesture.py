import cv2
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import math


MODEL_PATH = "hand_landmarker.task"
CSV_FILE = "hand_log.csv"


def write_csv_header():
    try:
        with open(CSV_FILE, "x", newline="") as f:
            writer = csv.writer(f)
            header = ["timestamp", "gesture"] + [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)]
            writer.writerow(header)
    except FileExistsError:
        pass


def record_landmarks(timestamp, gesture, landmarks):
    row = [timestamp, gesture]
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    row += xs + ys

    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def detect_gesture(landmarks):
    thumb = landmarks[4]
    index = landmarks[8]

    pinch_dist = distance(thumb, index)

    if pinch_dist < 0.05:
        return "pinch"

    fingertips = [8, 12, 16, 20]
    finger_up = 0
    for tip in fingertips:
        if landmarks[tip].y < landmarks[tip - 2].y:
            finger_up += 1

    if finger_up == 4:
        return "open_palm"
    if finger_up == 0:
        return "fist"

    return "unknown"


def main():
    write_csv_header()

    BaseOptions = python.BaseOptions
    HandLandmarker = vision.HandLandmarker
    HandLandmarkerOptions = vision.HandLandmarkerOptions
    VisionRunningMode = vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1
    )

    detector = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    ui_status = "READY"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = detector.detect(mp_image)

        gesture = "none"

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            gesture = detect_gesture(hand)

            # Draw landmarks
            for lm in hand:
                cx = int(lm.x * frame.shape[1])
                cy = int(lm.y * frame.shape[0])
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Log
            record_landmarks(time.time(), gesture, hand)

            # UI response
            if gesture == "open_palm":
                ui_status = "UI ON"
            elif gesture == "fist":
                ui_status = "PAUSED"
            elif gesture == "pinch":
                ui_status = "CLICK"

        # Display
        cv2.putText(frame, f"G: {gesture}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.putText(frame, f"STATUS: {ui_status}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 255, 100), 2)

        cv2.imshow("Smart Mirror (Python 3.13)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
