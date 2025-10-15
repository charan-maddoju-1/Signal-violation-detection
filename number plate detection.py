import cv2
import easyocr
import numpy as np

# Initialize EasyOCR
reader = easyocr.Reader(['en'])

# Load pre-trained Haar Cascade for number plates
plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect plates with Haar Cascade
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(50, 20)
    )

    for (x, y, w, h) in plates:
        plate_img = frame[y:y+h, x:x+w]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Preprocess plate for OCR
        plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        plate_thresh = cv2.adaptiveThreshold(
            plate_gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        # Resize for better OCR
        plate_resized = cv2.resize(plate_thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        # OCR
        result = reader.readtext(plate_resized)
        for (bbox, text, prob) in result:
            if prob > 0.5 and len(bbox) == 4:  # Only accept confident results with proper bbox
                try:
                    top_left, top_right, bottom_right, bottom_left = bbox
                    top_left = tuple(map(int, top_left))
                    bottom_right = tuple(map(int, bottom_right))
                    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                    cv2.putText(frame, text, (top_left[0], top_left[1]-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    print("Detected Number Plate:", text)
                except Exception as e:
                    print("Skipping OCR drawing due to error:", e)


    # Display the frame
    cv2.imshow("Number Plate Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
