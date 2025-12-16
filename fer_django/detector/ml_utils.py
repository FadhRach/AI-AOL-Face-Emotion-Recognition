"""
Model loader and prediction utilities
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from django.conf import settings

# Emotion labels
EMOTION_LABELS = {
    0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy',
    4: 'Sad', 5: 'Surprise', 6: 'Neutral'
}

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class FERDeepCNN(nn.Module):
    """Custom Deep CNN Model"""
    def __init__(self, num_classes=7):
        super().__init__()
        
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.25)
        
        self.conv2 = nn.Conv2d(64, 128, 5, padding=2)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.25)
        
        self.conv3 = nn.Conv2d(128, 512, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(512)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout(0.25)
        
        self.conv4 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.drop4 = nn.Dropout(0.25)
        
        self.flatten = nn.Flatten()
        
        self.fc1 = nn.Linear(512 * 14 * 14, 256)
        self.bn5 = nn.BatchNorm1d(256)
        self.drop5 = nn.Dropout(0.25)
        
        self.fc2 = nn.Linear(256, 512)
        self.bn6 = nn.BatchNorm1d(512)
        self.drop6 = nn.Dropout(0.25)
        
        self.fc3 = nn.Linear(512, num_classes)
    
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.drop1(x)
        
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.drop2(x)
        
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.drop3(x)
        
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.drop4(x)
        
        x = self.flatten(x)
        
        x = F.relu(self.bn5(self.fc1(x)))
        x = self.drop5(x)
        
        x = F.relu(self.bn6(self.fc2(x)))
        x = self.drop6(x)
        
        x = self.fc3(x)
        return x


class GrayscaleToRGBModel(nn.Module):
    """Wrapper for transformer models - converts grayscale to RGB"""
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
    
    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.base_model(x)


class ModelLoader:
    """Singleton model loader"""
    _instance = None
    _models = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def load_model(self, model_name):
        """Load model by name"""
        if model_name in self._models:
            return self._models[model_name]
        
        model_path = settings.MODEL_DIR / f"{model_name}.pth"
        
        try:
            if model_name == 'custom_cnn_model':
                model = FERDeepCNN(num_classes=7)
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.to(device)
                model.eval()
                
            elif model_name == 'face_emotion_model':
                from transformers import AutoModelForImageClassification
                base_model = AutoModelForImageClassification.from_pretrained(
                    'abhilash88/face-emotion-detection',
                    num_labels=7,
                    ignore_mismatched_sizes=True
                )
                model = GrayscaleToRGBModel(base_model)
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.to(device)
                model.eval()
                
            elif model_name == 'convnext_model':
                from transformers import ConvNextForImageClassification
                base_convnext = ConvNextForImageClassification.from_pretrained(
                    'facebook/convnext-tiny-224',
                    num_labels=7,
                    ignore_mismatched_sizes=True
                )
                model = GrayscaleToRGBModel(base_convnext)
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.to(device)
                model.eval()
            else:
                raise ValueError(f"Unknown model: {model_name}")
            
            self._models[model_name] = model
            return model
            
        except Exception as e:
            raise Exception(f"Failed to load model {model_name}: {str(e)}")
    
    def get_available_models(self):
        """Get list of available models"""
        return [
            {'name': 'custom_cnn_model', 'display_name': 'Custom Deep CNN'},
            {'name': 'face_emotion_model', 'display_name': 'Face Emotion Detection'},
            {'name': 'convnext_model', 'display_name': 'ConvNeXt Tiny'},
        ]


def preprocess_image(image, target_size=224):
    """Preprocess image for model prediction"""
    # Convert to PIL Image if needed
    if isinstance(image, np.ndarray):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = Image.fromarray(image)
    elif isinstance(image, bytes):
        from io import BytesIO
        image = Image.open(BytesIO(image))
        image = image.convert('L')
    else:
        image = image.convert('L')
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((target_size, target_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    return img_tensor, image


def predict_emotion(model, image):
    """Predict emotion from image"""
    img_tensor, processed_img = preprocess_image(image)
    
    with torch.no_grad():
        output = model(img_tensor)
        output = output['logits'] if isinstance(output, dict) else output
        probabilities = F.softmax(output, dim=1)
        predicted_class = probabilities.argmax(1).item()
        confidence = probabilities[0, predicted_class].item()
    
    # Get all probabilities
    all_probs = {}
    for i, prob in enumerate(probabilities[0].cpu().numpy()):
        all_probs[EMOTION_LABELS[i]] = float(prob)
    
    return {
        'emotion': EMOTION_LABELS[predicted_class],
        'confidence': float(confidence),
        'probabilities': all_probs,
        'predicted_class': int(predicted_class)
    }


def detect_faces(image):
    """Detect faces in image using OpenCV Haar Cascade"""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Convert to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale for detection
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    
    return faces
