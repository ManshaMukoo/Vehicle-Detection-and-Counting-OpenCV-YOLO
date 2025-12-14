import cv2
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
cap = cv2.VideoCapture("video.mp4")

ret, frame = cap.read()
H, W = frame.shape[:2]
count_line_position = int(H * 0.6)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

offset = 15

counts = {
    "motorbike": 0,
    "car": 0,
    "truck": 0,
    "bus": 0
}

crossed_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.15)

    cv2.line(frame,(0,count_line_position),(W,count_line_position),(0,255,255),3)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            x1,y1,x2,y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1
            cx = (x1+x2)//2
            cy = (y1+y2)//2

            obj_id = (label, cx//60, cy//60)

            # ---------------- MOTORBIKE (person-based) ----------------
            if label == "person":
                aspect = w / float(h)

                if 0.6 < aspect < 2.5 and w > 40 and h > 60:
                    if count_line_position-offset < cy < count_line_position+offset:
                        if obj_id not in crossed_ids:
                            counts["motorbike"] += 1
                            crossed_ids.add(obj_id)

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
                    cv2.putText(frame,"MOTORBIKE",(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
                    cv2.circle(frame,(cx,cy),4,(255,0,0),-1)

            # ---------------- VEHICLES (YOLO DIRECT) ----------------
            elif label in ["car", "truck", "bus"]:

                if count_line_position-offset < cy < count_line_position+offset:
                    if obj_id not in crossed_ids:
                        counts[label] += 1
                        crossed_ids.add(obj_id)

                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
                cv2.putText(frame,label.upper(),(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
                cv2.circle(frame,(cx,cy),4,(0,0,255),-1)

    # ---------------- DISPLAY COUNTS ----------------
    y = 40
    for k,v in counts.items():
        cv2.putText(frame,f"{k.upper()}: {v}",
                    (30,y),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        y += 40

    cv2.imshow("Vehicle Counter", frame)

    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyA
