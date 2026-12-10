import os
import cv2
import numpy as np
from function import (
    DATA_PATH,
    draw_styled_landmarks,
    extract_keypoints,
    mediapipe_detection,
    mp_hands,
    no_sequences,
    sequence_length,
)

# Actions to extract keypoints for (match subdirectories under Image/)
actions = ["Q", "W", "E"]

for action in actions:
    for sequence in range(no_sequences):
        os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

should_quit = False

with mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
) as hands:
    for action in actions:
        if should_quit:
            break
        for sequence in range(no_sequences):
            if should_quit:
                break
            frame_path = os.path.join("Image", action, f"{sequence}.png")
            if not os.path.isfile(frame_path):
                print(f"File not found: {frame_path}")
                continue

            frame = cv2.imread(frame_path)
            if frame is None or frame.size == 0:
                print(f"Error loading image: {frame_path}")
                continue

            for frame_num in range(sequence_length):
                image, results = mediapipe_detection(frame, hands)
                draw_styled_landmarks(image, results)

                if frame_num == 0:
                    cv2.putText(
                        image,
                        "STARTING COLLECTION",
                        (120, 200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        4,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        image,
                        f"Collecting frames for {action} Video Number {sequence}",
                        (15, 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("OpenCV Feed", image)
                    cv2.waitKey(200)
                else:
                    cv2.putText(
                        image,
                        f"Collecting frames for {action} Video Number {sequence}",
                        (15, 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("OpenCV Feed", image)

                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
                np.save(npy_path, keypoints)

                key = cv2.waitKey(10) & 0xFF
                if key in (ord("q"), 27):
                    should_quit = True
                    break

cv2.destroyAllWindows()
