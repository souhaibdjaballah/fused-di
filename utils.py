import numpy as np
import cv2
import torch
import random
import os
from skimage import restoration, morphology
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Reproducibility
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# Denoising
def tvd(img, weight=0.1):
    return restoration.denoise_tv_chambolle(img, weight=weight, channel_axis=None)

def nl_means(img, h=10):
    pu = np.uint8(255 * (img - img.min())/(img.max() - img.min()))
    dn = cv2.fastNlMeansDenoising(pu, None, h, 7, 21)
    return dn.astype(np.float32)/255*(img.max() - img.min()) + img.min()

def preprocess(img):
    return nl_means(tvd(img))

def postprocess(img):
    return morphology.remove_small_objects(img.astype(bool), min_size=50)

# Fuse difference images
def compute_lrn(img1, img2, a=0.7, b=0.2, g=0.1):
    eps = 0.00001
    dlr = np.abs(np.log((img1+eps)/(img2+eps)))
    dlr = (dlr - dlr.min())/(dlr.max() - dlr.min())
    dr = (np.maximum(img1,img2)+eps)/(np.minimum(img1,img2)+eps)
    dr = (dr - dr.min())/(dr.max() - dr.min())
    dnor = (np.maximum(img1,img2)-np.minimum(img1,img2))/(np.maximum(img1,img2)+np.minimum(img1,img2)+eps)
    return a*dlr + b*dr + g*dnor

# Measure and display results
def print_results(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred) * 100
    rec = recall_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred) * 100

    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    iou = (intersection / union * 100) if union > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy:  {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall:    {rec:.2f}%")
    print(f"F1 Score:  {f1:.2f}%")
    print(f"IoU:       {iou:.2f}%")
    print("Confusion Matrix:")
    print(cm)