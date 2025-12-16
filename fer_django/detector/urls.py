from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('upload/', views.upload_page, name='upload'),
    path('webcam/', views.webcam_page, name='webcam'),
    path('api/predict/', views.predict_view, name='api_predict'),
]
