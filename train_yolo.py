from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")  # o yolov9c-pose.pt

model.train(
    data="../dataset.yaml",
    imgsz=480,
    epochs=1,
    batch=1,
)
