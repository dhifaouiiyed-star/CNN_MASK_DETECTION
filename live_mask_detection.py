import cv2
import numpy as np
from tensorflow import keras
def main():
    model = keras.models.load_model("mask_detector_model.h5")
    print("[INFO] Model loaded successfully.")

    # Load the Haar Cascade face detector
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    labels = {0: "No Mask", 1: "Mask"}
    colors = {0: (0, 0, 255), 1: (0, 255, 0)}

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Try changing index to 1.")
        return

    print("[INFO] Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        for (x, y, w, h) in faces:
            # Crop, preprocess, and predict
            face_roi = frame[y : y + h, x : x + w]
            face_resized = cv2.resize(face_roi, (128, 128))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            face_normalized = face_rgb.astype("float32") / 255.0
            face_input = np.reshape(face_normalized, (1, 128, 128, 3))

            prediction = model.predict(face_input, verbose=0)
            predicted_class = np.argmax(prediction[0])
            confidence = prediction[0][predicted_class] * 100

            # Draw result
            label_text = f"{labels[predicted_class]} ({confidence:.1f}%)"
            color = colors[predicted_class]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Background for text readability
            (text_w, text_h), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame, (x, y - text_h - 10), (x + text_w, y), color, -1
            )
            cv2.putText(
                frame,
                label_text,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Show frame
        cv2.imshow("Mask Detection - Press Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Goodbye!")


if __name__ == "__main__":
    main()