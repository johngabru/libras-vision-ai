import cv2

camera = cv2.VideoCapture(0)

while True:

    sucesso, frame = camera.read()

    if not sucesso:
        break

    cv2.imshow("Camera", frame)

    tecla = cv2.waitKey(1)

    if tecla == ord("q"):
        break
    
camera.release()
cv2.destroyAllWindows()