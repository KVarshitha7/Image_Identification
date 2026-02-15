import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ---------------- IMAGE COLLECTION ----------------
def collect_images():
    label = input("Enter object name (label): ").strip()
    dataset_path = "dataset"
    label_path = os.path.join(dataset_path, label)
    os.makedirs(label_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    img_count = 0
    max_images = 30

    print("\nPress 'c' to capture | 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Image Collection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            img_count += 1
            cv2.imwrite(f"{label_path}/img_{img_count}.jpg", frame)
            print(f"Saved image {img_count}")

            if img_count >= max_images:
                break

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- PREPROCESSING ----------------
def preprocess_data():
    X, y = [], []
    dataset_path = "dataset"

    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img = cv2.imread(os.path.join(label_path, img_name))
                img = cv2.resize(img, (64, 64))
                img = img / 255.0
                X.append(img)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    le = LabelEncoder()
    y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    np.savez("data.npz",
             X_train=X_train,
             X_test=X_test,
             y_train=y_train,
             y_test=y_test)

    print("Data preprocessing completed!")

# ---------------- TRAIN CNN ----------------
def train_model():
    data = np.load("data.npz")
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    num_classes = len(set(y_train))
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    model = Sequential([
        tf.keras.Input(shape=(64, 64, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))
    model.save("image_identifier_model.h5")

    print("Model training completed!")

# ---------------- REAL-TIME PREDICTION ----------------
def real_time_prediction():
    model = tf.keras.models.load_model("image_identifier_model.h5")
    labels = os.listdir("dataset")

    le = LabelEncoder()
    le.fit(labels)

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.resize(frame, (64, 64))
        img = img / 255.0
        img = np.reshape(img, (1, 64, 64, 3))

        prediction = model.predict(img)
        label = le.inverse_transform([np.argmax(prediction)])[0]

        cv2.putText(frame, f"{label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Image Identification", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- MENU ----------------
while True:
    print("\n--- IMAGE IDENTIFICATION SYSTEM ---")
    print("1. Collect Images")
    print("2. Train Model")
    print("3. Real-Time Prediction")
    print("4. Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        collect_images()
    elif choice == "2":
        preprocess_data()
        train_model()
    elif choice == "3":
        real_time_prediction()
    elif choice == "4":
        print("Exiting system. Goodbye!")
        break
    else:
        print("Invalid choice. Try again.")
