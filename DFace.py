import cv2
import numpy as np

# --------- CONFIG ----------
FACE_PROTO = "opencv_face_detector.pbtxt"
FACE_MODEL = "opencv_face_detector_uint8.pb"

AGE_PROTO = "deploy_age.prototxt"
AGE_MODEL = "age_net.caffemodel"

AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]


MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

CONF_THRESHOLD = 0.7



def load_nets():
    face_net = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
    return face_net, age_net


def detect_faces_dnn(frame, face_net, conf_threshold=0.7):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_threshold:
            continue
        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if x2 > x1 and y2 > y1:
            faces.append((x1, y1, x2, y2, conf))
    return faces


def estimate_age(face_img, age_net):
    
    blob = cv2.dnn.blobFromImage(
        face_img, 1.0, (227, 227),
        MODEL_MEAN_VALUES, swapRB=False
    )
    age_net.setInput(blob)
    preds = age_net.forward()
    idx = int(preds[0].argmax())
    conf = float(preds[0][idx])
    return AGE_BUCKETS[idx], conf


def main():
    face_net, age_net = load_nets()

    cap = cv2.VideoCapture(0)  
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try another index (1,2,...) or use an image file.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        faces = detect_faces_dnn(frame, face_net, CONF_THRESHOLD)

        for (x1, y1, x2, y2, fconf) in faces:
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            age_label, age_conf = estimate_age(face, age_net)

           
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{age_label} ({age_conf:.2f})"
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face + Age (Lightweight)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
