from ultralytics import YOLO
import cv2

modelo = YOLO("yolov8n.pt")

capt = cv2.VideoCapture(0)

frame_nmr = -1
rset = True
while rset:
    frame_nmr += 1
    rset, frame = capt.read()
    if not rset:
        print("Erro de captura")
        break

    deteccoes = modelo(frame, verbose=False)[0]

    cv2.imshow("Webcam", deteccoes.plot())

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capt.release()
cv2.destroyAllWindows()