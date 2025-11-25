import cv2
import datetime
from ultralytics import solutions
NEW_W, NEW_H = 1920, 1080
cap = cv2.VideoCapture("vecteezy_turkey-istanbul-12-january-2023-traffic-in-a-high-away-in_35423109.mov")
assert cap.isOpened(), "Erro ao ler"
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
video_write = cv2.VideoWriter("Yolo/Videos/objContOutput.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (NEW_W, NEW_H))

line_points = [(0, 1500), (3840, 1000), (3840, 2160), (0, 2160)]
counter = solutions.ObjectCounter(model = "yolo11s.pt",
region=line_points, classes=[0, 1, 2],  # Classe 2 corresponde a carros no COCO dataset
persist=True)



while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video finalizado")
        break
    im0 = counter.count(im0)
    im0_final= cv2.resize(im0, (NEW_W, NEW_H))
    rec_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cv2.putText(im0, rec_time, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(im0, f"FPS: {cap.get(cv2.CAP_PROP_FPS):.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.putText(im0, f"WxH: {im0.shape[1]}x{im0.shape[0]}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.imshow("Detector de Carros", im0_final)
    video_write.write(im0)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
video_write.release()
cv2.destroyAllWindows()