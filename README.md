# Face Mask Detection using CNN

## Overview
This project implements a Face Mask Detection System using Convolutional Neural Networks (CNN) and Computer Vision techniques. The system detects whether individuals are wearing face masksin **real-time video feeds** or **uploaded images**
The face detection is handled using Haar Cascade Classifier, and mask classification is done with a CNN (based on VGG16).

## Features
- **Real-time Detection**: Detects face masks in live video feed from webcam.
- **Image-Based Detection**: Detects face masks in uploaded images.
- **High Accuracy**: Classifies masked vs unmasked faces reliably.
- **Easy to Use**: Simple interface for testing and usage.

## Technologies Used
- **Programming Language**: Python
- **Libraries**:
  - TensorFlow / Keras
  - OpenCV
  - NumPy
- **Model Architecture**: Custom CNN trained on face mask dataset (VGG16-based CNN)
- **Face Detection**: Haar Cascade Classifier (`haarcascade_frontalface_default.xml`)

## Installation

### Clone the Repository
```bash
git clone https://github.com/Bikashkr01/Face_Mask_Detection_using_CNN.git
cd Face_Mask_Detection_using_CNN
