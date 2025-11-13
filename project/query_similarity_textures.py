import os
import json
import numpy as np

def euclidean_distance(vec1, vec2):
    return float(np.linalg.norm(np.array(vec1) - np.array(vec2)))

def load_features(folder):
    features = {}
    for fname in os.listdir(folder):
        if fname.endswith('_features.json'):
            with open(os.path.join(folder, fname), 'r') as f:
                features[fname] = json.load(f)
    return features

def flatten_texture_features(feat):
    return feat['gabor'] + [feat['tamura_contrast']] + feat['tamura_directionality'] + [feat['tamura_roughness']]

def find_similar_images(query_path, features_folder, top_k=6):
    with open(query_path, 'r') as f:
        query_feat = json.load(f)
    query_vec = flatten_texture_features(query_feat)
    db = load_features(features_folder)
    results = []
    for fname, feat in db.items():
        vec = flatten_texture_features(feat)
        dist = euclidean_distance(query_vec, vec)
        results.append((fname, dist))
    results.sort(key=lambda x: x[1])
    return results[:top_k]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Find most similar Textures images.")
    parser.add_argument('--query', required=True, help='Path to query JSON feature file')
    parser.add_argument('--features', required=True, help='Folder with features JSONs')
    parser.add_argument('--topk', type=int, default=6, help='Number of similar images to return')
    args = parser.parse_args()
    results = find_similar_images(args.query, args.features, args.topk)
    for fname, dist in results:
        print(f"{fname}: distance={dist:.4f}")
