import cv2, mediapipe as mp

hands = mp.solutions.hands.Hands(False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open webcam"); raise SystemExit(1)

print("✅ MediaPipe test running. Press 'q' to quit.")
while True:
    ok, bgr = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    hr = hands.process(rgb)
    fr = face.process(rgb)

    # draw face box
    if fr.detections:
        for d in fr.detections:
            mp.solutions.drawing_utils.draw_detection(bgr, d)

    # draw hand landmarks
    if hr.multi_hand_landmarks:
        for lm in hr.multi_hand_landmarks:
            draw.draw_landmarks(bgr, lm, mp.solutions.hands.HAND_CONNECTIONS)

    cv2.imshow("MediaPipe Signals", bgr)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
