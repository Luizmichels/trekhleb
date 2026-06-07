from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib, numpy as np, base64, io
from PIL import Image, ImageOps

app = Flask(__name__)
CORS(app)
model = joblib.load('modelo_mlp.pkl')

def preprocess_image(image_data):
    # 1. Decodifica base64 → imagem grayscale
    img_bytes = base64.b64decode(image_data.split(',')[1])
    img = Image.open(io.BytesIO(img_bytes)).convert('L')
    arr = np.array(img)

    # 2. Encontra o bounding box do dígito (pixels não-pretos)
    coords = np.argwhere(arr > 50)
    if len(coords) == 0:
        return np.zeros(784)  # canvas vazio

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # 3. Recorta com uma margem ao redor do dígito
    pad = 16
    y_min = max(0, y_min - pad)
    x_min = max(0, x_min - pad)
    y_max = min(arr.shape[0], y_max + pad)
    x_max = min(arr.shape[1], x_max + pad)

    cropped = img.crop((x_min, y_min, x_max, y_max))

    # 4. Redimensiona para 20×20 (padrão MNIST) e centraliza em 28×28
    cropped = cropped.resize((20, 20), Image.LANCZOS)
    final = Image.new('L', (28, 28), 0)   # fundo preto
    final.paste(cropped, (4, 4))           # centraliza com 4px de borda

    # 5. Normaliza para [0, 1]
    return np.array(final).flatten() / 255.0

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['image']
    arr = preprocess_image(data)
    pred = model.predict([arr])[0]
    proba = model.predict_proba([arr])[0]
    return jsonify({
        'digit': int(pred),
        'confidence': float(proba.max()),
        'probabilities': proba.tolist()
    })

app.run(debug=True)
    