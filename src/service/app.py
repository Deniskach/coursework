from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io
import os
import base64
import cv2
import numpy as np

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
            cls_name = model.names[cls_id]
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
                label = f"{cls_name} {conf_val:.2f}"
                cv2.putText(
                    img_for_draw,
                    label,
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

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
