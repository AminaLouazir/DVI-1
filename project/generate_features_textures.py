import cv2
import numpy as np
import os
import json
from PIL import Image
from scipy import ndimage

def gabor_features(img, frequencies=[0.1, 0.2, 0.3], thetas=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """Extract Gabor filter responses."""
    feats = []
    for theta in thetas:
        for freq in frequencies:
            kernel = cv2.getGaborKernel((21, 21), 4.0, theta, 1.0/freq, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
            feats.append(float(np.mean(filtered)))
            feats.append(float(np.std(filtered)))
    return feats

def tamura_contrast(img):
    """Tamura contrast feature."""
    std = np.std(img)
    mean = np.mean(img)
    return float(std / (mean**0.25 + 1e-8))

def tamura_directionality(img, n_bins=16):
    """Tamura directionality histogram."""
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    ang = (ang + np.pi) % np.pi
    hist, _ = np.histogram(ang, bins=n_bins, range=(0, np.pi), weights=mag)
    hist = hist / (hist.sum() + 1e-8)
    return hist.tolist()

def tamura_roughness(img):
    """Tamura roughness feature."""
    local_means = ndimage.uniform_filter(img, size=7)
    return float(np.std(local_means))

def extract_texture_features(img_path):
    """Extract texture features from image."""
    try:
        if img_path.lower().endswith('.gif'):
            pil_img = Image.open(img_path).convert('RGB')
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        else:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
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
        print(f"Error: {e}")
        return None

def process_folder(input_folder, output_folder):
    """Process all images in folder."""
    os.makedirs(output_folder, exist_ok=True)
    
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
    images = [f for f in os.listdir(input_folder) if f.lower().endswith(exts)]
    
    for fname in images:
        img_path = os.path.join(input_folder, fname)
        features = extract_texture_features(img_path)
        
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
    parser = argparse.ArgumentParser(description="Extract texture features")
    parser.add_argument('--input', required=True, help='Input folder')
    parser.add_argument('--output', required=True, help='Output folder')
    args = parser.parse_args()
    
    process_folder(args.input, args.output)