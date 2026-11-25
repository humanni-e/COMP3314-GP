import numpy as np
import cv2
from sklearn.datasets import fetch_olivetti_faces

def apply_hist_eq(images):
    """Spreads pixel intensities to fix lighting variations."""
    eq_images = np.zeros_like(images)
    for i in range(len(images)):
        img_uint8 = (images[i] * 255).astype(np.uint8)
        eq_img = cv2.equalizeHist(img_uint8)
        eq_images[i] = eq_img.astype(np.float32) / 255.0
    return eq_images

def load_and_preprocess(seed=42, use_hist_eq=True):
    data = fetch_olivetti_faces(shuffle=True, random_state=seed)
    
    if use_hist_eq:
        images = apply_hist_eq(data.images)
    else:
        images = data.images
        
    X = images.reshape(400, -1).T
    y = data.target
    return X, y