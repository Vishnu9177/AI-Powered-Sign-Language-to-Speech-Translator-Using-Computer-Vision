import os
import string
import cv2

DIRECTORY = "Image"
LETTERS = list(string.ascii_uppercase)

for letter in LETTERS:
    os.makedirs(os.path.join(DIRECTORY, letter), exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Unable to open webcam (VideoCapture(0)).")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        count = {
            letter.lower(): len(os.listdir(os.path.join(DIRECTORY, letter)))
            for letter in LETTERS
        }

        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
        cv2.putText(
            frame,
            "Press a-z to save, ESC to quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        roi = frame[40:400, 0:300]
        cv2.imshow("data", frame)
        cv2.imshow("ROI", roi)

        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC
            break
        if ord("a") <= key <= ord("z"):
            char = chr(key)
            letter = char.upper()
            out_path = os.path.join(DIRECTORY, letter, f"{count[char]}.png")
            cv2.imwrite(out_path, roi)
finally:
    cap.release()
    cv2.destroyAllWindows()
