import numpy as np
from skimage import io
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu

from utils import (
    seed_everything, preprocess, compute_lrn, tvd, postprocess, print_results
)

seed = 3407
data_path = "../Raw_SAR_Datasets/"

if __name__ == "__main__":
    seed_everything(seed)
    # Load and preprocess
    img1 = io.imread(data_path + 'Yellow_River_1.bmp').astype(np.float32)
    img2 = io.imread(data_path + 'Yellow_River_2.bmp').astype(np.float32)
    gt = io.imread(data_path + 'Yellow_River_gt.bmp').astype(np.uint8)

    img1_proc = preprocess(img1)
    img2_proc = preprocess(img2)

    # Compute fused difference image
    diff_img = compute_lrn(img1_proc, img2_proc)
    if diff_img.ndim > 2:
        diff_img = diff_img.mean(axis=-1)

    diff_img = tvd(diff_img)

    # Binary mask with Otsu Threshold
    th = threshold_otsu(diff_img)
    binary = diff_img > th

    # Post-process and clean small objects
    binary_clean = postprocess(binary)

    plt.figure(figsize=(12, 6))
    plt.subplot(121)
    plt.imshow(binary_clean, 'gray')
    plt.axis('off')
    plt.subplot(122)
    plt.imshow(gt, 'gray')
    plt.axis('off')
    plt.show()

    gt_mask = gt.astype(bool)
    # Flatten and compute metrics
    y_true = gt_mask.flatten()
    y_pred = binary_clean.flatten()
    print_results(y_true, y_pred)