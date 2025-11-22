import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# Load model
model = load_model("emotion_model.h5")

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Start webcam
cap = cv2.VideoCapture(0)

# Haar cascade for face detection
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        
        # Extract face region (from original frame, NOT gray)
        roi_color = frame[y:y+h, x:x+w]

        # Convert to RGB, resize to 48x48
        roi_color = cv2.resize(roi_color, (48, 48))
        roi_rgb = cv2.cvtColor(roi_color, cv2.COLOR_BGR2RGB)

        # Normalize + reshape
        roi = roi_rgb.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)   # Shape = (1,48,48,3)

        # Predict emotion
        predictions = model.predict(roi)[0]
        max_index = np.argmax(predictions)
        emotion = emotion_labels[max_index]
        confidence = predictions[max_index]

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)

        # ----------- TEXT ABOVE BAR (TOP) -----------
        text_y = y - 35
        label = f"{emotion} ({confidence*100:.1f}%)"
        cv2.putText(frame, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # ----------- CONFIDENCE BAR (BETWEEN TEXT + BOX) -----------
        bar_y1 = y - 30
        bar_y2 = y - 10
        bar_x1 = x
        bar_x2 = x + w

        # Bar border
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255,255,255), 2)

        # Filled part
        fill = int(w * confidence)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill, bar_y2), (0,255,0), -1)

    # Show frame
    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()