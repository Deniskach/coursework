from ultralytics import YOLO
import os


DATA_YAML = "data_split/data.yaml"
EPOCHS = 30
IMGSZ = 640
BATCH = 16


def main():
    # Загружаем модель
    model = YOLO("yolo11s.pt")

    # Запускаем обучение
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project="runs",
        name="yolo11s_baseline",
        exist_ok=True,
    )

    print("Обучение завершено. Веса сохранены в runs/yolo11s_baseline/weights/best.pt")


if __name__ == "__main__":
    main()
