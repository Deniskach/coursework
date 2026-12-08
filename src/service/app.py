from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io
import os
import base64
import cv2
import numpy as np


# Словарь для расшифровки классов (ГОСТ Р 52290-2004)
CLASS_NAMES = {
    # Светофоры
    "redyellowTrafficLights": "Красно-желтый светофор",
    "yellowTrafficLights": "Желтый светофор",
    "redTrafficLights": "Красный светофор",
    "greenTrafficLights": "Зеленый светофор",
    "TrafficLights": "Светофор",
    # Предупреждающие знаки (1.x)
    "1.1": "Железнодорожный переезд со шлагбаумом",
    "1.6": "Пересечение равнозначных дорог",
    "1.8": "Светофорное регулирование",
    "1.11.1": "Опасный поворот направо",
    "1.12": "Опасные повороты",
    "1.12.2": "Опасные повороты",
    "1.15": "Скользкая дорога",
    "1.17": "Искусственная неровность",
    "1.19": "Опасная обочина",
    "1.22": "Пешеходный переход",
    "1.23": "Дети",
    "1.25": "Дорожные работы",
    "1.26": "Перегон скота",
    "1.27": "Дикие животные",
    "1.31": "Тоннель",
    "1.33": "Прочие опасности",
    "1.34.2": "Направление поворота",
    # Знаки приоритета (2.x)
    "2.1": "Главная дорога",
    "2.2": "Конец главной дороги",
    "2.3.1": "Пересечение с второстепенной дорогой",
    "2.3.2": "Примыкание второстепенной дороги",
    "2.3.3": "Примыкание второстепенной дороги",
    "2.4": "Уступите дорогу",
    "2.5": "Движение без остановки запрещено",
    "2.6": "Преимущество встречного движения",
    "2.7": "Преимущество перед встречным движением",
    # Запрещающие знаки (3.x)
    "3.1": "Въезд запрещен",
    "3.2": "Движение запрещено",
    "3.13": "Ограничение высоты",
    "3.18.1": "Поворот направо запрещен",
    "3.20": "Обгон запрещен",
    "3.21": "Конец запрещения обгона",
    "3.24": "Ограничение максимальной скорости",
    "3.24.1": "Ограничение скорости 20 км/ч",
    "3.24.2": "Ограничение скорости 30 км/ч",
    "3.24.3": "Ограничение скорости 40 км/ч",
    "3.24.4": "Ограничение скорости 50 км/ч",
    "3.24.5": "Ограничение скорости 60 км/ч",
    "3.24.6": "Ограничение скорости 70 км/ч",
    "3.24.7": "Ограничение скорости 80 км/ч",
    "3.24.8": "Ограничение скорости 90 км/ч",
    "3.24.9": "Ограничение скорости 100 км/ч",
    "3.24.10": "Ограничение скорости 110 км/ч",
    "3.24.11": "Ограничение скорости 130 км/ч",
    "3.25": "Подача звукового сигнала запрещена",
    "3.27": "Остановка запрещена",
    "3.28": "Стоянка запрещена",
    "3.31": "Конец всех ограничений",
    "3.36": "Конец зоны с ограничением скорости",
    # Предписывающие знаки (4.x)
    "4.1.1": "Движение прямо",
    "4.1.2": "Движение направо",
    "4.1.3": "Движение налево",
    "4.1.4": "Движение прямо или направо",
    "4.1.5": "Движение прямо или налево",
    "4.1.6": "Движение направо или налево",
    "4.2.1": "Объезд препятствия справа",
    "4.2.2": "Объезд препятствия слева",
    "4.2.3": "Объезд препятствия справа или слева",
    "4.3": "Круговое движение",
    # Знаки особых предписаний (5.x)
    "5.1": "Автомагистраль",
    "5.5": "Дорога с односторонним движением",
    "5.6": "Конец дороги с односторонним движением",
    "5.7.1": "Выезд на дорогу с односторонним движением",
    "5.14": "Полоса для маршрутных транспортных средств",
    "5.16": "Место остановки автобуса и (или) троллейбуса",
    "5.19.1": "Пешеходный переход",
    "5.19.2": "Пешеходный переход",
    "5.20": "Искусственная неровность",
    # Информационные знаки (6.x)
    "6.3.1": "Место для разворота",
    "6.3.2": "Зона для разворота",
    "6.4": "Парковка (парковочное место)",
    "6.6": "Подземный пешеходный переход",
    "6.7": "Надземный пешеходный переход",
    "6.8.3": "Тупик",
    "6.16": "Стоп-линия",
    # Знаки сервиса (7.x)
    "7.3": "Пункт первой медицинской помощи",
    "7.4": "Пункт питания",
    "7.5": "Питьевая вода",
    # Знаки дополнительной информации (8.x)
    "8.1.1": "Расстояние до объекта",
    "8.2.1": "Зона действия",
    "8.5.4": "Направление действия",
    "8.13": "Направление главной дороги",
    "8.22.1": "Препятствие",
    "8.22.3": "Препятствие",
}


app = FastAPI(title="Russian Road Signs Detection API")

MODEL_PATH = "weights/best.pt"
model = None


@app.on_event("startup")
async def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Модель не найдена по пути {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("Модель успешно загружена!")


@app.get("/health")
def health():
    if model is None:
        return JSONResponse(
            status_code=503, content={"status": "error", "message": "Model not loaded"}
        )
    return {"status": "ok", "message": "Service is ready"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0, description="Порог уверенности"),
    return_image: bool = Query(
        False, description="Вернуть картинку с нарисованными рамками (base64)"
    ),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Некорректный файл изображения")

    results = model(image, conf=confidence)

    detections = []
    # Копируем картинку для рисования (если нужно)
    img_for_draw = np.array(image) if return_image else None

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_raw = model.names[cls_id]
            cls_name = CLASS_NAMES.get(cls_raw, f"Знак {cls_raw}")
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append(
                {
                    "class": cls_name,
                    "confidence": round(conf_val, 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                }
            )

            # Рисуем рамку на картинке
            if return_image:
                cv2.rectangle(
                    img_for_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
                )

                # Рисуем текст через PIL (он поддерживает кириллицу)
                from PIL import ImageDraw, ImageFont

                # Конвертируем numpy array обратно в PIL Image для рисования текста
                pil_img = Image.fromarray(img_for_draw)
                draw = ImageDraw.Draw(pil_img)

                # Загружаем шрифт DejaVu (он есть в Docker после установки fonts-dejavu-core)
                try:
                    font = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16
                    )
                except IOError:
                    font = (
                        ImageFont.load_default()
                    )  # Запасной вариант, если шрифт не найден

                label = f"{cls_name} {conf_val:.2f}"

                # Рисуем текст с черной обводкой для читаемости
                draw.text(
                    (int(x1), int(y1) - 20),
                    label,
                    font=font,
                    fill=(0, 255, 0),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )

                # Возвращаем обратно в numpy array для OpenCV
                img_for_draw = np.array(pil_img)

    response = {
        "filename": file.filename,
        "detections_count": len(detections),
        "detections": detections,
    }

    if return_image and len(detections) > 0:
        # Конвертируем картинку обратно в JPEG и кодируем в base64
        _, buffer = cv2.imencode(".jpg", cv2.cvtColor(img_for_draw, cv2.COLOR_RGB2BGR))
        img_base64 = base64.b64encode(buffer).decode("utf-8")
        response["image_base64"] = img_base64

    return response


from fastapi.responses import HTMLResponse


@app.get("/", response_class=HTMLResponse)
async def main_page():
    return """
    <html>
        <head>
            <title>Russian Road Signs Detector</title>
            <style>
                body { font-family: Arial; margin: 40px; }
                .container { max-width: 800px; margin: auto; }
                img { max-width: 100%; border: 2px solid #ccc; margin-top: 20px; }
                .loader { display: none; color: blue; }
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Детектор дорожных знаков</h2>
                <p>Выберите изображение для распознавания:</p>
                <input type="file" id="fileInput" accept="image/*">
                <button onclick="uploadImage()">Распознать</button>
                <p id="loader" class="loader">Обработка... Подождите.</p>
                
                <div id="result">
                    <img id="resultImage" style="display:none;" />
                    <pre id="resultJson" style="background: #f4f4f4; padding: 10px; display:none;"></pre>
                </div>
            </div>

            <script>
                async function uploadImage() {
                    const fileInput = document.getElementById('fileInput');
                    if (fileInput.files.length === 0) return alert('Выберите файл!');
                    
                    document.getElementById('loader').style.display = 'block';
                    document.getElementById('resultImage').style.display = 'none';
                    document.getElementById('resultJson').style.display = 'none';

                    const formData = new FormData();
                    formData.append('file', fileInput.files[0]);

                    try {
                        const response = await fetch('/predict?return_image=true', {
                            method: 'POST',
                            body: formData
                        });
                        const data = await response.json();
                        
                        if (data.image_base64) {
                            document.getElementById('resultImage').src = 'data:image/jpeg;base64,' + data.image_base64;
                            document.getElementById('resultImage').style.display = 'block';
                        }
                        
                        const jsonStr = JSON.stringify(data.detections, null, 2);
                        document.getElementById('resultJson').textContent = "Найдено объектов: " + data.detections_count + "\\n\\n" + jsonStr;
                        document.getElementById('resultJson').style.display = 'block';
                    } catch (error) {
                        alert('Ошибка при запросе');
                    } finally {
                        document.getElementById('loader').style.display = 'none';
                    }
                }
            </script>
        </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
