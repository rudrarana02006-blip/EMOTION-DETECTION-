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
        
    frame_h, frame_w = frame.shape[:2]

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
        roi = np.expand_dims(roi, axis=0)    # Shape = (1,48,48,3)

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

        # ----------- [NEW] GRADIENT CONFIDENCE BAR -----------
        bar_y1 = y - 30
        bar_y2 = y - 10
        bar_x1 = x
        bar_x2 = x + w
        h_bar = bar_y2 - bar_y1 # Bar height (e.g., 20)

        # Calculate filled width
        fill = int(w * confidence)

        if w > 0: # Only draw if width is positive
            
            # --- 1. Create the full gradient (width w) ---
            
            # Define BGR colors for the gradient
            red = (0, 0, 255)
            yellow = (0, 255, 255)
            green = (0, 255, 0)
            purple = (255, 0, 128) # A nice magenta/purple

            # Define the 3 segments (for 4 colors)
            w1 = int(w / 3)
            w2 = int(w / 3)
            w3 = w - w1 - w2 # Remainder to ensure total width is w
            
            # Create each color channel row
            # B channel: Red(0) -> Yellow(0) -> Green(0) -> Purple(255)
            b_channel = np.concatenate((
                np.linspace(red[0], yellow[0], w1, dtype=np.uint8),
                np.linspace(yellow[0], green[0], w2, dtype=np.uint8),
                np.linspace(green[0], purple[0], w3, dtype=np.uint8)
            ))

            # G channel: Red(0) -> Yellow(255) -> Green(255) -> Purple(0)
            g_channel = np.concatenate((
                np.linspace(red[1], yellow[1], w1, dtype=np.uint8),
                np.linspace(yellow[1], green[1], w2, dtype=np.uint8),
                np.linspace(green[1], purple[1], w3, dtype=np.uint8)
            ))
            
            # R channel: Red(255) -> Yellow(255) -> Green(0) -> Purple(128)
            r_channel = np.concatenate((
                np.linspace(red[2], yellow[2], w1, dtype=np.uint8),
                np.linspace(yellow[2], green[2], w2, dtype=np.uint8),
                np.linspace(green[2], purple[2], w3, dtype=np.uint8)
            ))

            # --- 2. Combine channels and tile to bar height ---
            gradient_row = np.stack((b_channel, g_channel, r_channel), axis=-1)
            gradient_bar = np.tile(gradient_row, (h_bar, 1, 1))
            
            # --- 3. Draw the filled part of the gradient (with edge clipping) ---
            if fill > 0:
                # Get the full source slice
                filled_gradient_slice = gradient_bar[:, :fill]

                # --- Define Target (Frame) Coords ---
                y1_target = bar_y1
                y2_target = bar_y2
                x1_target = bar_x1
                x2_target = bar_x1 + fill

                # --- Define Source (Gradient) Coords ---
                y1_source = 0
                y2_source = h_bar
                x1_source = 0
                x2_source = fill

                # --- Clip Coords if Out-of-Bounds ---
                # (Frame dimensions are already gotten at start of loop)

                # Clip TOP edge
                if y1_target < 0:
                    y1_source = y1_source - y1_target # (e.g., y1_source - (-15) = 15)
                    y1_target = 0
                
                # Clip BOTTOM edge
                if y2_target > frame_h:
                    y2_source = y2_source - (y2_target - frame_h)
                    y2_target = frame_h
                    
                # Clip LEFT edge
                if x1_target < 0:
                    x1_source = x1_source - x1_target
                    x1_target = 0

                # Clip RIGHT edge
                if x2_target > frame_w:
                    x2_source = x2_source - (x2_target - frame_w)
                    x2_target = frame_w

                # --- Paste the (now correctly-sized) slice ---
                # Only paste if the resulting slice is valid
                if y1_target < y2_target and x1_target < x2_target:
                    frame[y1_target:y2_target, x1_target:x2_target] = \
                        filled_gradient_slice[y1_source:y2_source, x1_source:x2_source]

        # Bar border (draw this *after* the gradient fill to frame it)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255,255,255), 2)

    # Show frame
    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()