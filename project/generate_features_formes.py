import cv2
import numpy as np
import os
import json
from PIL import Image

def fourier_descriptors(contour, n_descriptors=20):
    """Extract normalized Fourier descriptors from contour."""
    contour = contour.squeeze()
    if contour.ndim != 2 or contour.shape[0] < 4:
        return [0.0] * n_descriptors
    
    # Complex representation
    complex_contour = contour[:, 0] + 1j * contour[:, 1]
    
    # FFT
    descriptors = np.fft.fft(complex_contour)
    descriptors = np.fft.fftshift(descriptors)
    
    # Take middle coefficients
    center = len(descriptors) // 2
    descriptors = descriptors[center-n_descriptors//2:center+n_descriptors//2]
    
    # Normalize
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

def extract_formes_features(img_path):
    """Extract shape features from image."""
    try:
        if img_path.lower().endswith('.gif'):
            pil_img = Image.open(img_path).convert('RGB')
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        else:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return None
        
        # Edge detection
        edges = cv2.Canny(img, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if not contours:
            return None
        
        # Largest contour
        largest = max(contours, key=cv2.contourArea)
        
        # Extract features
        fd = fourier_descriptors(largest, n_descriptors=20)
        dh = direction_histogram(largest, n_bins=36)
        
        return {
            'fourier_descriptors': fd,
            'direction_histogram': dh
        }
    except Exception as e:
        print(f"Error: {e}")
        return None

def process_folder(input_folder, output_folder):
    """Process all images in folder."""
    os.makedirs(output_folder, exist_ok=True)
    
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
    images = [f for f in os.listdir(input_folder) if f.lower().endswith(exts)]
    
    for fname in images:
        img_path = os.path.join(input_folder, fname)
        features = extract_formes_features(img_path)
        
        if features:
            features['original_image_name'] = fname
            base = os.path.splitext(fname)[0]
            out_path = os.path.join(output_folder, base + '_features.json')
            
            with open(out_path, 'w') as f:
                json.dump(features, f, indent=2)
            
            print(f"✓ {fname}")
        else:
            print(f"✗ {fname}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract shape features")
    parser.add_argument('--input', required=True, help='Input folder')
    parser.add_argument('--output', required=True, help='Output folder')
    args = parser.parse_args()
    
    process_folder(args.input, args.output)