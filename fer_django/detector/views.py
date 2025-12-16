from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from PIL import Image
import base64
from io import BytesIO
import numpy as np

from .ml_utils import ModelLoader, predict_emotion, detect_faces


def index(request):
    """Main page"""
    return render(request, 'detector/index.html')


def upload_page(request):
    """Image upload and prediction"""
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            model_name = request.POST.get('model', 'custom_cnn_model')
            use_face_detection = request.POST.get('use_face_detection') == 'on'
            
            # Process image
            image = Image.open(request.FILES['image'])
            
            # Face detection
            if use_face_detection:
                img_array = np.array(image)
                faces = detect_faces(img_array)
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    image = image.crop((x, y, x+w, y+h))
            
            # Predict
            model_loader = ModelLoader()
            model = model_loader.load_model(model_name)
            result = predict_emotion(model, image)
            
            # Save image
            file_path = default_storage.save(f'uploads/{request.FILES["image"].name}', request.FILES['image'])
            image_url = default_storage.url(file_path)
            
            return render(request, 'detector/upload.html', {
                'result': result,
                'image_url': image_url
            })
        except Exception as e:
            return render(request, 'detector/upload.html', {'error': str(e)})
    
    return render(request, 'detector/upload.html')


def webcam_page(request):
    """Webcam real-time detection"""
    return render(request, 'detector/webcam.html')


@csrf_exempt
def predict_view(request):
    """API endpoint for prediction"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        model_name = request.POST.get('model', 'custom_cnn_model')
        
        # Get image from file or base64
        if 'image' in request.FILES:
            image = Image.open(request.FILES['image'])
        elif 'image_data' in request.POST:
            image_data = request.POST['image_data'].split(',')[1] if ',' in request.POST['image_data'] else request.POST['image_data']
            image = Image.open(BytesIO(base64.b64decode(image_data)))
        else:
            return JsonResponse({'error': 'No image provided'}, status=400)
        
        # Detect face and get coordinates
        img_array = np.array(image)
        faces = detect_faces(img_array)
        face_box = None
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_box = [int(x), int(y), int(w), int(h)]
            # Crop to face for prediction
            image = image.crop((x, y, x+w, y+h))
        
        # Predict
        model_loader = ModelLoader()
        model = model_loader.load_model(model_name)
        result = predict_emotion(model, image)
        
        # Add face box coordinates to result
        if face_box:
            result['face_box'] = face_box
        
        return JsonResponse(result)
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
