import time, cv2

# Prefer AVFoundation on macOS; fall back to default if needed
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

# Set modest resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Could not open webcam")
    raise SystemExit(1)

print("✅ Camera opened. Press 'q' to quit.")
frames = 0
t0 = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("❌ Failed to grab frame")
        break

    frames += 1
    if frames % 30 == 0:
        fps = frames / (time.time() - t0)
        cv2.setWindowTitle("Camera Test", f"Camera Test — ~{fps:.1f} FPS")

    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
