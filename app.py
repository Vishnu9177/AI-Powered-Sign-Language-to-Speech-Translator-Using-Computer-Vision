import cv2
import numpy as np
from keras.models import model_from_json
from function import (
    draw_styled_landmarks,
    extract_keypoints,
    load_labels,
    mediapipe_detection,
    mp_hands,
    sequence_length,
)

with open("model.json", "r", encoding="utf-8") as json_file:
    model_json = json_file.read()

model = model_from_json(model_json)
model.load_weights("model.h5")
trained_actions = load_labels("labels.json", num_classes=model.output_shape[-1])

sequence = []
sentence = []
accuracy = []
predictions = []
threshold = 0.8

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Unable to open webcam (VideoCapture(0)).")

try:
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            cropframe = frame[40:400, 0:300]
            image, results = mediapipe_detection(cropframe, hands)
            draw_styled_landmarks(image, results)
            frame[40:400, 0:300] = image
            cv2.rectangle(frame, (0, 40), (300, 400), (255, 0, 0), 2)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-sequence_length:]

            if len(sequence) == sequence_length:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                pred_idx = int(np.argmax(res))
                predictions.append(pred_idx)

                if (
                    len(predictions) >= 10
                    and len(set(predictions[-10:])) == 1
                    and res[pred_idx] > threshold
                ):
                    predicted_label = trained_actions[pred_idx]
                    if not sentence or predicted_label != sentence[-1]:
                        sentence.append(predicted_label)
                        accuracy.append(float(res[pred_idx] * 100))

                if len(sentence) > 1:
                    sentence = sentence[-1:]
                    accuracy = accuracy[-1:]

            cv2.rectangle(frame, (0, 0), (300, 40), (245, 117, 16), -1)
            output_text = (
                f"Output: {sentence[-1]} ({accuracy[-1]:.1f}%)"
                if sentence
                else "Output: ..."
            )
            cv2.putText(
                frame,
                output_text,
                (3, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("OpenCV Feed", frame)

            if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
