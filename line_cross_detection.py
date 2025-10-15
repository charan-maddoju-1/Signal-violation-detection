import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)

STOP_LINE_Y = 300
MIN_CONTOUR_AREA = 500
TRAFFIC_ROI = (50, 50, 50, 50)

# Keep track of object positions
tracked_objects = {}  # id -> {'centroid': (x,y), 'crossed': False}
next_object_id = 0
violation_count = 0

def get_centroid(bbox):
    x, y, w, h = bbox
    return (x + w//2, y + h//2)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 480))

    # --- Traffic light detection ---
    x, y, w, h = TRAFFIC_ROI
    roi = frame[y:y+h, x:x+w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0,120,70])
    upper_red1 = np.array([10,255,255])
    lower_red2 = np.array([170,120,70])
    upper_red2 = np.array([180,255,255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    red_detected = cv2.countNonZero(mask_red) > 500

    cv2.rectangle(frame, (x, y), (x+w, y+h), (255,255,0), 2)
    text_color = (0,0,255) if red_detected else (0,255,0)
    cv2.putText(frame, "RED SIGNAL" if red_detected else "GREEN/YELLOW", (50,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,text_color,2)

    # --- Motion detection ---
    fgmask = fgbg.apply(frame)
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    current_objects = []

    for cnt in contours:
        if cv2.contourArea(cnt) > MIN_CONTOUR_AREA:
            x1, y1, w1, h1 = cv2.boundingRect(cnt)
            cx, cy = get_centroid((x1,y1,w1,h1))
            cv2.rectangle(frame, (x1,y1),(x1+w1,y1+h1),(0,255,0),2)
            cv2.circle(frame,(cx,cy),5,(255,0,0),-1)
            current_objects.append({'bbox':(x1,y1,w1,h1), 'centroid':(cx,cy)})

    # --- Assign IDs to current objects ---
    new_tracked = {}
    for obj in current_objects:
        cx, cy = obj['centroid']
        matched_id = None
        # simple nearest neighbor
        for oid, data in tracked_objects.items():
            prev_cx, prev_cy = data['centroid']
            if abs(cx - prev_cx) < 30 and abs(cy - prev_cy) < 30:
                matched_id = oid
                break
        if matched_id is None:
            matched_id = next_object_id
            next_object_id += 1

        new_tracked[matched_id] = {'centroid':(cx,cy), 'crossed': tracked_objects.get(matched_id, {}).get('crossed', False)}

        # --- Check crossing ---
        prev_cy = tracked_objects.get(matched_id, {}).get('centroid', (cx,cy))[1]
        if red_detected and not new_tracked[matched_id]['crossed']:
            # From above to below
            if prev_cy < STOP_LINE_Y <= cy:
                new_tracked[matched_id]['crossed'] = True
                cv2.putText(frame,"VIOLATION DETECTED!",(150,250),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),3)
                violation_count += 1
                filename = f"violation_{violation_count}_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"[INFO] Violation saved: {filename}")

    tracked_objects = new_tracked

    # --- Draw stop line ---
    cv2.line(frame,(0,STOP_LINE_Y),(frame.shape[1],STOP_LINE_Y),(0,0,255),2)

    cv2.imshow("Traffic Violation Detection", frame)
    cv2.imshow("Foreground Mask", fgmask)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
