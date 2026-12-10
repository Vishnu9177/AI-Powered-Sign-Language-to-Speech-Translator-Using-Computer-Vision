import json
import os
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard
from function import DATA_PATH, no_sequences, sequence_length

actions = ["Q", "W", "E"]
label_map = {label: num for num, label in enumerate(actions)}


def load_frame_keypoints(file_path):
    res = np.load(file_path, allow_pickle=True)
    if not isinstance(res, np.ndarray) or res.shape != (63,):
        return np.zeros(63, dtype=np.float64)
    return res.astype(np.float64)


sequences, labels = [], []
for action in actions:
    for sequence in range(no_sequences):
        window = []
        complete = True
        for frame_num in range(sequence_length):
            file_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
            if not os.path.isfile(file_path):
                print(f"Missing frame {file_path}; skipping sequence {action}/{sequence}")
                complete = False
                break
            window.append(load_frame_keypoints(file_path))
        if complete and len(window) == sequence_length:
            sequences.append(window)
            labels.append(label_map[action])

if not sequences:
    raise RuntimeError(f"No valid training sequences found under {DATA_PATH}.")

X = np.array(sequences)
y = to_categorical(labels, num_classes=len(actions)).astype(int)
print("X shape:", X.shape)
print("y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, random_state=42, stratify=labels
)

log_dir = os.path.join("Logs")
tb_callback = TensorBoard(log_dir=log_dir)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation="relu", input_shape=(sequence_length, 63)))
model.add(LSTM(128, return_sequences=True, activation="relu"))
model.add(LSTM(64, return_sequences=False, activation="relu"))
model.add(Dense(64, activation="relu"))
model.add(Dense(32, activation="relu"))
model.add(Dense(len(actions), activation="softmax"))

model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
model.fit(X_train, y_train, epochs=200, callbacks=[tb_callback])
model.summary()

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

with open("model.json", "w", encoding="utf-8") as json_file:
    json_file.write(model.to_json())
model.save("model.h5")

with open("labels.json", "w", encoding="utf-8") as labels_file:
    json.dump(actions, labels_file, indent=2)
