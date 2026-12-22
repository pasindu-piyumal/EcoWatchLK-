import cv2

CAMERA_INDEX = 1

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Cannot open Camo camera.")
    exit()

print("Camo camera opened successfully.")
print("Press Q to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Waiting for camera frames...")
        continue

    cv2.imshow("EcoWatch LK - iPhone Live Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
