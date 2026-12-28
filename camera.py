import math
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode
)


def draw_hand(frame, hand):
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in hand]
    if len(points) < 21:
        return

    palm_size = math.dist(points[0], points[9])
    if palm_size > 0:
        pinch_ratio = 100 * math.dist(points[4], points[8]) / palm_size
        cv2.line(frame, points[4], points[8], (255, 0, 255), 3)
        cv2.putText(frame, f"{pinch_ratio:.1f}%", points[9],
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    for tip_id in (4, 8, 12, 16, 20):
        x, y = points[tip_id]
        cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)
        cv2.putText(frame, f"({x}, {y})", (x - 35, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)


def main():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=r"C:\Users\DSU\Downloads\hand_landmarker.task"
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2
    )

    last_ms = -1
    detector = None
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Unable to access camera")
        detector = HandLandmarker.create_from_options(options)

        while True:
            ret, frame = camera.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            last_ms = max(last_ms + 1, time.monotonic_ns() // 1_000_000)

            result = detector.detect_for_video(image, last_ms)

            count = len(result.hand_landmarks)

            cv2.putText(
                frame,
                f"Hands: {count}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            for hand in result.hand_landmarks:
                draw_hand(frame, hand)

            cv2.imshow("Hand Gesture Recognition", frame)
            cv2.imshow("GrayScale", gray)

            if cv2.waitKey(1) & 0xFF == ord('a'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

        if detector is not None:
            detector.close()


if __name__ == "__main__":
    main()
