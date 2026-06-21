import cv2
import numpy as np
import time
import urllib.request
import os
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Model downloaded!")

latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=result_callback
)

cap = cv2.VideoCapture(0)
time.sleep(2)

print("Capturing background... Stay out of frame for 3 seconds")
for i in range(30):
    ret, background = cap.read()
background = cv2.flip(background, 1)

focus_x, focus_y, focus_w, focus_h = 200, 100, 300, 300
focus_mode = False
region_points = []
custom_mask = None
draw_mode = False
canvas = None
prev_draw_point = None

def is_pinch(landmarks):
    thumb = landmarks[4]
    index = landmarks[8]
    dist = ((thumb.x - index.x)**2 + (thumb.y - index.y)**2)**0.5
    return dist < 0.05

def is_pointing_up(landmarks):
    index_up = landmarks[8].y < landmarks[6].y
    middle_down = landmarks[12].y > landmarks[10].y
    return index_up and middle_down

def is_fist(landmarks):
    fingers_down = all(landmarks[tip].y > landmarks[tip-2].y for tip in [8, 12, 16, 20])
    return fingers_down

print("Controls: F=Focus | R=Reset Region | C=Clear Canvas | Q=Quit")
print("Gestures: Pinch=Partial Invisibility | Left 1 finger=Full Invisibility | Right 1 finger=Draw")
timestamp = 0

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        output = frame.copy()

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        landmarker.detect_async(mp_image, timestamp)
        timestamp += 1

        full_invisible = False
        partial_invisible = False

        if latest_result and latest_result.hand_landmarks:
            for i, hand_landmarks in enumerate(latest_result.hand_landmarks):
                handedness = latest_result.handedness[i][0].category_name

                if handedness == "Left" and is_pointing_up(hand_landmarks):
                    full_invisible = True

                if is_pinch(hand_landmarks):
                    partial_invisible = True

                if handedness == "Right" and is_pointing_up(hand_landmarks):
                    draw_mode = True
                    index_tip = hand_landmarks[8]
                    cx, cy = int(index_tip.x * w), int(index_tip.y * h)
                    if prev_draw_point is not None:
                        cv2.line(canvas, prev_draw_point, (cx, cy), (0, 180, 180), 3)
                    prev_draw_point = (cx, cy)
                elif is_fist(hand_landmarks):
                    draw_mode = False
                    prev_draw_point = None
                else:
                    prev_draw_point = None

                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(output, (cx, cy), 4, (0, 255, 0), -1)

                connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                for connection in connections:
                    start = hand_landmarks[connection.start]
                    end = hand_landmarks[connection.end]
                    sx, sy = int(start.x * w), int(start.y * h)
                    ex, ey = int(end.x * w), int(end.y * h)
                    cv2.line(output, (sx, sy), (ex, ey), (255, 255, 255), 2)

        if full_invisible:
            output = background.copy()

        elif partial_invisible:
            if custom_mask is not None:
                mask = custom_mask
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.rectangle(mask, (focus_x, focus_y), (focus_x + focus_w, focus_y + focus_h), 255, -1)
            mask_inv = cv2.bitwise_not(mask)
            fg = cv2.bitwise_and(frame, frame, mask=mask)
            bg = cv2.bitwise_and(background, background, mask=mask_inv)
            output = cv2.add(fg, bg)

        if focus_mode and not full_invisible:
            if custom_mask is not None:
                mask = custom_mask
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.rectangle(mask, (focus_x, focus_y), (focus_x + focus_w, focus_y + focus_h), 255, -1)
            fg = cv2.bitwise_and(frame, frame, mask=mask)
            bg = cv2.bitwise_and(background, background, mask=cv2.bitwise_not(mask))
            output = cv2.add(fg, bg)

        output = cv2.add(output, canvas)

        for pt in region_points:
            cv2.circle(output, pt, 5, (0, 255, 255), -1)

        cv2.putText(output, f"Focus: {'ON' if focus_mode else 'OFF'} | Draw: {'ON' if draw_mode else 'OFF'}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(output, "Q=Quit | F=Focus | R=Reset | C=Clear", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("RealityFrame - invisibility_fx", output)

        def mouse_click(event, x, y, flags, param):
            global region_points, custom_mask
            if event == cv2.EVENT_LBUTTONDOWN and len(region_points) < 4:
                region_points.append((x, y))
                if len(region_points) == 4:
                    mask = np.zeros((h, w), dtype=np.uint8)
                    pts = np.array(region_points, dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)
                    custom_mask = mask

        cv2.setMouseCallback("RealityFrame - invisibility_fx", mouse_click)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            focus_mode = not focus_mode
            custom_mask = None
            region_points = []
        elif key == ord('r'):
            region_points = []
            custom_mask = None
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            prev_draw_point = None
            draw_mode = False

cap.release()
cv2.destroyAllWindows()