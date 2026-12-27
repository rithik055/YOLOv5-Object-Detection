YOLOv5 Object Detection


![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange?logo=pytorch)
![YOLOv5](https://img.shields.io/badge/YOLOv5-Object_Detection-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-blue?logo=opencv)
![License](https://img.shields.io/badge/License-GPL--3.0-red)



An object detection project using YOLOv5, Python, PyTorch, and OpenCV to identify and locate objects in images.

About the Project

This project uses the YOLOv5 deep learning model to perform real-time object detection and image-based object recognition.

The model identifies objects, draws bounding boxes around detected objects, and displays confidence scores.

Technologies Used
Python
YOLOv5
PyTorch
OpenCV
Deep Learning
Computer Vision
Features
Object detection in images
Bounding box visualization
Object classification
Confidence score display
Detection using pretrained YOLOv5 weights
Project Structure
text
YOLOv5-Object-Detection/
│
├── data/
├── models/
├── utils/
├── detect.py
├── train.py
├── val.py
├── export.py
├── requirements.txt
└── README.md

Installation

1. Clone the repository

bash
git clone https://github.com/rithik055/YOLOv5-Object-Detection.git


2. Navigate to the project directory

bash
cd YOLOv5-Object-Detection


3. Install dependencies

bash
pip install -r requirements.txt

Run Object Detection

Download the pretrained YOLOv5s weights if they are not already available:

bash
python3 -c "import torch; torch.hub.download_url_to_file('https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt', 'yolov5s.pt')"


Run detection on an image:

bash
python3 detect.py --weights yolov5s.pt --source path/to/image.jpg --view-img

Output

The detected images are saved automatically in:

text
runs/detect/exp/

Applications
Traffic monitoring
Object recognition
Surveillance systems
Computer vision applications
Image analysis


## Detection Results

YOLOv5 detects objects in images and displays bounding boxes with confidence scores.

### Sample Detection Output

![YOLOv5 Detection Result](screenshots/detection-result.jpg)

### Detected Objects

- Persons: 2
- Bicycle: 1
- Buses: 2
- Traffic Light: 1

### Model Information

- Model: YOLOv5s
- Framework: PyTorch
- Input: Image
- Device: CPU




Author :

 Suryawanshi Rithik Rajendra

GitHub: https://github.com/rithik055

If you found this project useful, feel free to star the repository!