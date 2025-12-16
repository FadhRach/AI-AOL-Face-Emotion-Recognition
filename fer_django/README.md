# Django FER - Facial Expression Recognition

Simple Django app untuk deteksi ekspresi wajah menggunakan Deep Learning.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
python manage.py runserver
```

Buka browser: **http://localhost:8000**

## 📁 Struktur Project

```
fer_django/
├── config/              # Django settings & URLs
├── detector/            # Main app
│   ├── templates/       # HTML templates (Tailwind CSS)
│   ├── ml_utils.py      # Model loader & prediction
│   └── views.py         # Views untuk web & API
├── media/               # Uploaded images
└── manage.py
```

## ✨ Fitur

- **Upload Image** - Upload foto untuk deteksi emosi
- **Webcam Real-time** - Deteksi emosi langsung dari kamera
- **3 Model** - Custom CNN, Face Emotion, ConvNeXt
- **7 Emosi** - Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- **REST API** - Endpoint `/api/predict/` untuk integrasi

## 🎯 Pages

- `/` - Homepage
- `/upload/` - Upload & analyze image
- `/webcam/` - Real-time webcam detection
- `/api/predict/` - API endpoint (POST)

## 🔧 Models

Model harus ada di folder `../model/`:
- `custom_cnn_model.pth` (110 MB)
- `face_emotion_model.pth` (327 MB)  
- `convnext_model.pth` (106 MB)

## 💡 API Usage

```python
import requests

url = "http://localhost:8000/api/predict/"
files = {'image': open('photo.jpg', 'rb')}
data = {'model': 'custom_cnn_model'}

response = requests.post(url, files=files, data=data)
print(response.json())
```

## 🎨 Tech Stack

- Django 5.2.7
- Tailwind CSS (via CDN)
- PyTorch
- OpenCV
- Vanilla JavaScript

---

**Made with ❤️ using Django**
