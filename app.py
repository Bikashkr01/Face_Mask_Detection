from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import threading
import base64
import os
from io import BytesIO
from PIL import Image

app = Flask(__name__)

# Global variables
model = None
haar = None
cap = None
is_detecting = False
detection_stats = {
    'total_faces': 0,
    'with_mask': 0,
    'without_mask': 0,
    'last_update': None
}

# Face tracking variables
face_tracker = {}
face_id_counter = 0
tracking_threshold = 0.3  # IoU threshold for face matching

def load_models():
    global model, haar
    try:
        # Check if model file exists
        if not os.path.exists('face_mask_vgg16.h5'):
            raise FileNotFoundError("Model file 'face_mask_vgg16.h5' not found")
        
        # Load your trained model
        model = load_model('face_mask_vgg16.h5')
        print("Model loaded successfully")
        
        # Check if Haar cascade file exists
        if not os.path.exists('haarcascade_frontalface_default.xml'):
            raise FileNotFoundError("Haar cascade file 'haarcascade_frontalface_default.xml' not found")
        
        # Load Haar cascade for face detection
        haar = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
        
        # Verify cascade loaded properly
        if haar.empty():
            raise ValueError("Failed to load Haar cascade classifier")
        
        print("Haar cascade loaded successfully")
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        raise e

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    intersection = (xi2 - xi1) * (yi2 - yi1)
    union = w1 * h1 + w2 * h2 - intersection
    
    return intersection / union if union > 0 else 0.0

def track_faces(current_faces):
    """Track faces to prevent duplicate counting"""
    global face_tracker, face_id_counter
    
    tracked_faces = []
    used_tracker_ids = set()
    
    for face_box in current_faces:
        x, y, w, h = face_box
        best_match_id = None
        best_iou = 0
        
        # Find best matching existing face
        for face_id, tracker_data in face_tracker.items():
            if face_id in used_tracker_ids:
                continue
                
            last_box = tracker_data['last_box']
            iou = calculate_iou(face_box, last_box)
            
            if iou > best_iou and iou > tracking_threshold:
                best_iou = iou
                best_match_id = face_id
        
        if best_match_id is not None:
            # Update existing tracker
            face_tracker[best_match_id]['last_box'] = face_box
            face_tracker[best_match_id]['frames_since_seen'] = 0
            tracked_faces.append((face_box, best_match_id))
            used_tracker_ids.add(best_match_id)
        else:
            # Create new tracker
            face_id_counter += 1
            face_tracker[face_id_counter] = {
                'last_box': face_box,
                'frames_since_seen': 0,
                'total_detections': 0
            }
            tracked_faces.append((face_box, face_id_counter))
    
    # Update frames since seen for unused trackers
    for face_id in face_tracker:
        if face_id not in used_tracker_ids:
            face_tracker[face_id]['frames_since_seen'] += 1
    
    # Remove old trackers (not seen for 30 frames)
    face_tracker = {k: v for k, v in face_tracker.items() 
                   if v['frames_since_seen'] < 30}
    
    return tracked_faces

def is_valid_face(face_roi):
    """Additional validation to ensure detected region is likely a face"""
    try:
        # Check if face region has reasonable dimensions
        h, w = face_roi.shape[:2]
        if h < 40 or w < 40:  # Increased minimum size
            return False
        
        # Check aspect ratio (faces are typically wider than tall)
        aspect_ratio = w / h
        if aspect_ratio < 0.7 or aspect_ratio > 1.3:  # Stricter aspect ratio
            return False
        
        # Check if the region has enough contrast (faces have varying brightness)
        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        std_dev = np.std(gray_roi)
        if std_dev < 20:  # Higher contrast requirement
            return False
        
        # Check for reasonable brightness (not too dark or too bright)
        mean_brightness = np.mean(gray_roi)
        if mean_brightness < 30 or mean_brightness > 220:
            return False
        
        # Check for face-like features using edge detection
        edges = cv2.Canny(gray_roi, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        if edge_density < 0.05 or edge_density > 0.4:  # Reasonable edge density
            return False
        
        return True
    except:
        return False

def detect_face_mask(face_roi):
    try:
        # Validate if this is likely a face before processing
        if not is_valid_face(face_roi):
            return "INVALID", 0.0
            
        img = cv2.resize(face_roi, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        prediction = model.predict(img, verbose=0)[0][0]
        # Fix the logic: if prediction > 0.5, it means NO MASK (class 1), else MASK (class 0)
        if prediction > 0.5:
            return "NO MASK", prediction
        else:
            return "MASK", 1 - prediction
    except Exception as e:
        print(f"Detection error: {str(e)}")
        return "ERROR", 0.0

def generate_frames():
    global cap, is_detecting
    cap = cv2.VideoCapture(0)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    while is_detecting:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from camera")
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Enhanced face detection parameters for better accuracy
        # Apply histogram equalization for better contrast
        gray = cv2.equalizeHist(gray)
        
        faces = haar.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Smaller scale factor for better detection
            minNeighbors=7,    # Higher minNeighbors to reduce false positives
            minSize=(60, 60),  # Larger minimum size to avoid small objects
            maxSize=(400, 400), # Reasonable maximum size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Track faces to prevent duplicate counting
        tracked_faces = track_faces(faces)
        
        for (x, y, w, h), face_id in tracked_faces:
            face_roi = frame[y:y+h, x:x+w]
            result, confidence = detect_face_mask(face_roi)
            
            # Skip invalid faces
            if result == "INVALID":
                continue
                
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Only count new faces (first time seeing this face_id)
            if face_tracker[face_id]['total_detections'] == 0:
                detection_stats['total_faces'] += 1
                if result == "MASK":
                    detection_stats['with_mask'] += 1
                else:
                    detection_stats['without_mask'] += 1
                detection_stats['last_update'] = cv2.getTickCount()
            
            # Update tracker
            face_tracker[face_id]['total_detections'] += 1
            face_tracker[face_id]['last_result'] = result
            face_tracker[face_id]['last_confidence'] = confidence
            
            color = (0, 255, 0) if result == "MASK" else (0, 0, 255)
            label = f"{result} ({confidence:.1%})"
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            print("Error: Could not encode frame")
            break
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    if cap:
        cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start_detection():
    global is_detecting
    if not is_detecting:
        is_detecting = True
        return jsonify({"status": "started"})
    return jsonify({"status": "already_running"})

@app.route('/stop', methods=['POST'])
def stop_detection():
    global is_detecting, cap
    is_detecting = False
    if cap:
        cap.release()
        cap = None
    return jsonify({
        "status": "stopped",
        "final_stats": detection_stats
    })

@app.route('/detect', methods=['POST'])
def detect():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        # Extract base64 image data
        try:
            if ',' in data['image']:
                image_data = data['image'].split(',')[1]
            else:
                image_data = data['image']
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
                
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            return jsonify({"error": f"Invalid image data: {str(e)}"}), 400
        
        # Process the image
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Apply histogram equalization for better contrast
        gray = cv2.equalizeHist(gray)
        
        # Enhanced face detection parameters for better accuracy
        faces = haar.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Smaller scale factor for better detection
            minNeighbors=7,    # Higher minNeighbors to reduce false positives
            minSize=(60, 60),  # Larger minimum size to avoid small objects
            maxSize=(400, 400), # Reasonable maximum size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        results = []
        valid_faces = 0
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            result, confidence = detect_face_mask(face_roi)
            
            # Skip invalid faces
            if result == "INVALID":
                continue
                
            valid_faces += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            color = (0, 255, 0) if result == "MASK" else (0, 0, 255)
            label = f"{result} ({confidence:.1%})"
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            results.append({
                "position": [int(x), int(y), int(w), int(h)],
                "result": result,
                "confidence": float(confidence)
            })
        
        # Convert back to base64 for response
        _, buffer = cv2.imencode('.jpg', frame)
        processed_image = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            "faces_detected": valid_faces,
            "results": results,
            "processed_image": f"data:image/jpeg;base64,{processed_image}"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/status')
def status():
    return jsonify({
        "detecting": is_detecting,
        "stats": detection_stats
    })

@app.route('/reset_stats', methods=['POST'])
def reset_stats():
    global detection_stats, face_tracker, face_id_counter
    detection_stats = {
        'total_faces': 0,
        'with_mask': 0,
        'without_mask': 0,
        'last_update': None
    }
    face_tracker = {}
    face_id_counter = 0
    return jsonify({"status": "stats_reset"})

if __name__ == '__main__':
    try:
        load_models()
        print("Starting Flask application...")
        app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"Failed to start application: {str(e)}")
        print("Please ensure all required files are present:")
        print("- face_mask_vgg16.h5 (trained model)")
        print("- haarcascade_frontalface_default.xml (Haar cascade)")