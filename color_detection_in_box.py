import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Stop line Y-coordinate (adjust based on your model)
stop_line_y = 300  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ---- Traffic Light ROI ----
    x, y, w, h = 100, 100, 50, 50  # adjust to your LED position
    roi = frame[y:y+h, x:x+w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # HSV ranges
    red_lower1 = np.array([0, 100, 100]); red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([160, 100, 100]); red_upper2 = np.array([179, 255, 255])
    green_lower = np.array([40, 50, 50]); green_upper = np.array([90, 255, 255])
    yellow_lower = np.array([15, 100, 100]); yellow_upper = np.array([35, 255, 255])

    # Masks
    red_mask = cv2.inRange(hsv, red_lower1, red_upper1) | cv2.inRange(hsv, red_lower2, red_upper2)
    green_mask = cv2.inRange(hsv, green_lower, green_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

    # Detect colors
    light_color = None
    if cv2.countNonZero(red_mask) > 50:
        light_color = "RED"
    elif cv2.countNonZero(green_mask) > 50:
        light_color = "GREEN"
    elif cv2.countNonZero(yellow_mask) > 50:
        light_color = "YELLOW"

    if light_color:
        cv2.putText(frame, f"Traffic Light: {light_color}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # ---- Stop Line ----
    cv2.line(frame, (0, stop_line_y), (frame.shape[1], stop_line_y), (0, 0, 255), 2)

    # Show
    cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)  # ROI box
    cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
