# 🎭 Facial Expression Recognition with Deep Learning

Deep Learning project untuk mendeteksi ekspresi wajah menggunakan CNN, Face Emotion Model, dan ConvNeXt. Dikembangkan dengan PyTorch dan Django.

## 📋 Project Structure

```
AOL AI/
├── model/                    # Trained models (*.pth files)
│   ├── custom_cnn_model.pth
│   ├── face_emotion_model.pth
│   └── convnext_model.pth
├── images/                   # Training & validation dataset
│   ├── train/               # 7 emotion classes
│   └── validation/          # 7 emotion classes
├── fer_django/              # Django web application
│   ├── config/              # Django settings
│   ├── detector/            # Main app (views, ML utils, templates)
│   ├── media/               # Uploaded images
│   └── manage.py
├── Notebooks/               # Jupyter notebooks untuk training
└── README.md               # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch
- Django 5.0+
- Webcam (untuk real-time detection)

### Installation

1. **Clone repository**
```bash
git clone <repository-url>
cd "AOL AI"
```

2. **Install dependencies**
```bash
cd fer_django
pip install -r requirements.txt
```

3. **Run Django server**
```bash
python manage.py runserver
```

4. **Open browser**
```
http://localhost:8000
```

## 🎯 Features

### ✅ Web Interface
- **Upload Image** - Analyze emotion dari foto
- **Real-time Webcam** - Deteksi emotion secara langsung
- **Face Detection Box** - Kotak hijau menunjukkan wajah yang terdeteksi
- **Model Switching** - Pilih antara 3 model berbeda

### 🧠 3 Deep Learning Models
1. **Custom Deep CNN** (Fast) - 110MB
2. **Face Emotion Detection** (Balanced) - 327MB  
3. **ConvNeXt Tiny** (Accurate) - 106MB

### 😊 7 Emotion Classes
- Angry 😠
- Disgust 🤢
- Fear 😨
- Happy 😊
- Sad 😢
- Surprise 😮
- Neutral 😐

## 📱 Usage

### Web Interface

1. **Upload Mode**
   - Pilih model
   - Upload gambar
   - Lihat hasil deteksi

2. **Webcam Mode**
   - Pilih model
   - Klik "Start Camera"
   - Wajah akan otomatis terdeteksi dengan kotak hijau
   - Hasil ditampilkan real-time

### API Endpoint

**POST** `/api/predict/`

**Request:**
```bash
curl -X POST http://localhost:8000/api/predict/ \
  -F "image=@photo.jpg" \
  -F "model=custom_cnn_model"
```

**Response:**
```json
{
  "emotion": "Happy",
  "confidence": 95.3,
  "probabilities": {
    "angry": 0.5,
    "disgust": 0.2,
    "fear": 1.0,
    "happy": 95.3,
    "neutral": 2.0,
    "sad": 0.5,
    "surprise": 0.5
  },
  "face_box": [100, 150, 200, 250]
}
```

## 🛠️ Tech Stack

- **Framework**: Django 5.2.7
- **Deep Learning**: PyTorch 2.0+
- **Computer Vision**: OpenCV
- **Frontend**: Tailwind CSS
- **Database**: SQLite3

## 📊 Dataset

Dataset terdiri dari 35,887 gambar grayscale 48x48 pixels:
- **Training**: ~28,000 images
- **Validation**: ~7,000 images
- **Classes**: 7 emotions

## 🎓 Model Performance

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| Custom CNN | 110MB | ⚡⚡⚡ Fast | Good |
| Face Emotion | 327MB | ⚡⚡ Medium | Better |
| ConvNeXt | 106MB | ⚡ Slower | Best |

## 📝 Development

### Project Structure
```
fer_django/
├── detector/
│   ├── templates/detector/     # HTML templates
│   │   ├── base.html          # Base template
│   │   ├── index.html         # Homepage
│   │   ├── upload.html        # Upload page
│   │   └── webcam.html        # Webcam page
│   ├── ml_utils.py            # Model loader & prediction
│   ├── views.py               # Django views
│   └── urls.py                # URL routing
└── config/
    ├── settings.py            # Django settings
    └── urls.py                # Main URL config
```

### Key Components

**Model Loader** (`ml_utils.py`)
- Singleton pattern untuk caching models
- Support 3 model architectures
- Automatic device selection (CUDA/CPU)

**Face Detection**
- OpenCV Haar Cascade
- Real-time bounding box
- Auto-crop untuk prediction

**Webcam Detection**
- 720p video resolution
- Canvas overlay untuk visualization
- Configurable detection interval (800ms)

## 🚧 Future Improvements

- [ ] Deploy to cloud (Heroku/Railway)
- [ ] Add batch processing
- [ ] Emotion history tracking
- [ ] Export results to CSV
- [ ] Multi-face detection
- [ ] Mobile responsive improvements

## 👨‍💻 Author

BINUS University - Semester 3 AI Project

## 📄 License

This project is for educational purposes.

---

**Made with ❤️ using Django & PyTorch**
