from flask import Flask, render_template, request, url_for, send_from_directory, jsonify
from PIL import Image
import os
import cv2
import numpy as np
import json
from scipy import ndimage
from scipy.spatial import distance
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static/uploads')
FORMES_FEATURES_FOLDER = os.path.join(BASE_DIR, 'static/formes_features')
TEXTURES_FEATURES_FOLDER = os.path.join(BASE_DIR, 'static/textures_features')
FORMES_SOURCE = os.path.join(BASE_DIR, 'Formes/Formes')
TEXTURES_SOURCE = os.path.join(BASE_DIR, 'Textures/Textures')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FORMES_FEATURES_FOLDER, exist_ok=True)
os.makedirs(TEXTURES_FEATURES_FOLDER, exist_ok=True)

@app.route('/image/<mode>/<filename>')
def serve_image(mode, filename):
    if mode == 'formes':
        folder = FORMES_SOURCE
    elif mode == 'textures':
        folder = TEXTURES_SOURCE
    else:
        folder = UPLOAD_FOLDER
    
    file_path = os.path.join(folder, filename)
    if not os.path.exists(file_path):
        base_name = os.path.splitext(filename)[0]
        for ext in ['.gif', '.png', '.jpg', '.jpeg', '.bmp']:
            test_path = os.path.join(folder, base_name + ext)
            if os.path.exists(test_path):
                return send_from_directory(folder, base_name + ext)
    
    return send_from_directory(folder, filename)

def fourier_descriptors(contour, n_descriptors=20):
    """Extract normalized Fourier descriptors from contour."""
    contour = contour.squeeze()
    if contour.ndim != 2 or contour.shape[0] < 4:
        return [0.0] * n_descriptors
    
    # Create complex representation
    complex_contour = contour[:, 0] + 1j * contour[:, 1]
    
    # FFT
    descriptors = np.fft.fft(complex_contour)
    descriptors = np.fft.fftshift(descriptors)
    
    # Take middle coefficients (skip DC)
    center = len(descriptors) // 2
    descriptors = descriptors[center-n_descriptors//2:center+n_descriptors//2]
    
    # Normalize: translation invariant (skip DC), scale invariant (divide by magnitude)
    descriptors = np.abs(descriptors)
    if descriptors[0] > 0:
        descriptors = descriptors / descriptors[0]
    
    return descriptors[:n_descriptors].tolist()

def direction_histogram(contour, n_bins=36):
    """Histogram of edge directions."""
    contour = contour.squeeze()
    if len(contour.shape) != 2 or contour.shape[0] < 2:
        return [0.0] * n_bins
    
    deltas = np.diff(contour, axis=0)
    angles = np.arctan2(deltas[:, 1], deltas[:, 0])
    angles = (angles + 2 * np.pi) % (2 * np.pi)
    
    hist, _ = np.histogram(angles, bins=n_bins, range=(0, 2 * np.pi), density=True)
    return hist.tolist()

def extract_formes_features(image_path):
    try:
        if image_path.lower().endswith('.gif'):
            pil_img = Image.open(image_path).convert('RGB')
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        else:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return None
        
        # Edge detection
        edges = cv2.Canny(img, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if not contours:
            return None
        
        # Largest contour
        largest = max(contours, key=cv2.contourArea)
        
        # Features
        fd = fourier_descriptors(largest, n_descriptors=20)
        dh = direction_histogram(largest, n_bins=36)
        
        return {
            'fourier_descriptors': fd,
            'direction_histogram': dh
        }
    except Exception as e:
        logger.error(f"Error extracting features from {image_path}: {e}")
        return None

def gabor_features(img, frequencies=[0.1, 0.2, 0.3], thetas=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    feats = []
    for theta in thetas:
        for freq in frequencies:
            kernel = cv2.getGaborKernel((21, 21), 4.0, theta, 1.0/freq, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
            feats.append(float(np.mean(filtered)))
            feats.append(float(np.std(filtered)))
    return feats

def tamura_contrast(img):
    std = np.std(img)
    mean = np.mean(img)
    return float(std / (mean**0.25 + 1e-8))

def tamura_directionality(img, n_bins=16):
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    ang = (ang + np.pi) % np.pi
    hist, _ = np.histogram(ang, bins=n_bins, range=(0, np.pi), weights=mag)
    hist = hist / (hist.sum() + 1e-8)
    return hist.tolist()

def tamura_roughness(img):
    local_means = ndimage.uniform_filter(img, size=7)
    return float(np.std(local_means))

def extract_texture_features(image_path):
    try:
        if image_path.lower().endswith('.gif'):
            pil_img = Image.open(image_path).convert('RGB')
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        else:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return None
        
        # Extract features
        gabor = gabor_features(img)
        contrast = tamura_contrast(img)
        directionality = tamura_directionality(img)
        roughness = tamura_roughness(img)
        
        # Normalize
        gabor = np.array(gabor)
        directionality = np.array(directionality)
        
        # Handle NaN/inf
        gabor = np.nan_to_num(gabor, nan=0.0, posinf=0.0, neginf=0.0)
        directionality = np.nan_to_num(directionality, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize with safety checks
        gabor_norm = gabor / (np.linalg.norm(gabor) + 1e-10)
        dir_norm = directionality / (np.linalg.norm(directionality) + 1e-10)
        
        # Clean final output
        gabor_norm = np.nan_to_num(gabor_norm, nan=0.0).tolist()
        dir_norm = np.nan_to_num(dir_norm, nan=0.0).tolist()
        contrast = float(np.nan_to_num(contrast, nan=0.0))
        roughness = float(np.nan_to_num(roughness, nan=0.0))
        
        return {
            'gabor': gabor_norm,
            'tamura_contrast': contrast,
            'tamura_directionality': dir_norm,
            'tamura_roughness': roughness
        }
    except Exception as e:
        logger.error(f"Error extracting texture features from {image_path}: {e}")
        return None

def flatten_formes(feat):
    """Flatten and normalize shape features."""
    fd = np.array(feat['fourier_descriptors'])
    dh = np.array(feat['direction_histogram'])
    
    # Normalize each feature set separately
    fd_norm = fd / (np.linalg.norm(fd) + 1e-10)
    dh_norm = dh / (np.linalg.norm(dh) + 1e-10)
    
    return np.concatenate([fd_norm, dh_norm]).tolist()

def flatten_texture(feat):
    """Flatten and normalize texture features."""
    gabor = np.array(feat['gabor'])
    contrast = feat['tamura_contrast']
    directionality = np.array(feat['tamura_directionality'])
    roughness = feat['tamura_roughness']
    
    # Normalize Gabor features (mean and std for each filter)
    gabor_norm = gabor / (np.linalg.norm(gabor) + 1e-10)
    
    # Normalize directionality histogram
    dir_norm = directionality / (np.linalg.norm(directionality) + 1e-10)
    
    # Scale single-value features
    contrast_scaled = contrast / 100.0
    roughness_scaled = roughness / 100.0
    
    vec = np.concatenate([gabor_norm, [contrast_scaled], dir_norm, [roughness_scaled]])
    return vec.tolist()

def load_features(folder):
    features = {}
    try:
        for fname in os.listdir(folder):
            if fname.endswith('_features.json'):
                with open(os.path.join(folder, fname), 'r') as f:
                    features[fname] = json.load(f)
    except Exception as e:
        logger.error(f"Error loading features: {e}")
    return features

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/', methods=['POST'])
def search():
    try:
        mode = request.form.get('mode', 'formes')
        file = request.files.get('image')
        
        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded image
        filename = file.filename
        img_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(img_path)
        
        # Extract features
        if mode == 'formes':
            features = extract_formes_features(img_path)
            features_folder = FORMES_FEATURES_FOLDER
            source_folder = FORMES_SOURCE
            flatten = flatten_formes
        else:
            features = extract_texture_features(img_path)
            features_folder = TEXTURES_FEATURES_FOLDER
            source_folder = TEXTURES_SOURCE
            flatten = flatten_texture
        
        if features is None:
            return jsonify({'error': 'Could not extract features'}), 400
        
        # Save features
        features['original_image_name'] = filename
        json_path = os.path.join(features_folder, 
                                 os.path.splitext(filename)[0] + '_features.json')
        with open(json_path, 'w') as f:
            json.dump(features, f, indent=2)
        
        # Load database
        query_vec = flatten(features)
        db = load_features(features_folder)
        db.pop(os.path.basename(json_path), None)
        
        # Calculate distances using combined metrics
        results = []
        
        for fname, feat in db.items():
            try:
                vec = flatten(feat)
                if len(vec) != len(query_vec):
                    continue
                
                # Simple Euclidean distance on normalized features
                dist = np.linalg.norm(np.array(query_vec) - np.array(vec))
                
                # Get image name
                img_name = feat.get('original_image_name')
                if not img_name:
                    base_name = fname.replace('_features.json', '')
                    for ext in ['.gif', '.jpg', '.jpeg', '.png', '.bmp']:
                        if os.path.exists(os.path.join(source_folder, base_name + ext)):
                            img_name = base_name + ext
                            break
                    if not img_name:
                        img_name = base_name + '.gif'
                
                results.append({
                    'fname': fname.replace('_features.json', ''),
                    'dist': float(dist),
                    'img_url': url_for('serve_image', mode=mode, filename=img_name),
                    'img_name': img_name
                })
            except Exception as e:
                logger.error(f"Error processing {fname}: {e}")
                continue
        
        # Sort and return top 6
        results.sort(key=lambda x: x['dist'])
        
        return jsonify({
            'results': results[:6],
            'mode': mode,
            'metric': 'Euclidean',
            'query_image': url_for('serve_image', mode='upload', filename=filename)
        })
        
    except Exception as e:
        logger.error(f"Error in search: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)