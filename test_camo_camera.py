import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Cannot open Camo using MSMF.")
    exit()

print("Camo opened using Media Foundation.")

time.sleep(3)

for i in range(30):
    ret, frame = cap.read()

    if ret and frame is not None:
        print(
            f"Frame {i}: "
            f"Min={frame.min()}, Max={frame.max()}, "
            f"Mean={frame.mean():.2f}"
        )

        cv2.imshow("Camo - MSMF Test", frame)

        if cv2.waitKey(100) & 0xFF == ord("q"):
            break
    else:
        print("No frame received.")

cap.release()
cv2.destroyAllWindows()