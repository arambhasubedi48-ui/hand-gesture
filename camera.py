import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Unable to access camera")
    camera.release()
    exit()

try:
    while True:
        ret, frame = camera.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cv2.imshow("Hand Gesture Recognition", frame)
        cv2.imshow("GrayScale", gray)

        if cv2.waitKey(1) & 0xFF == ord('a'):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()