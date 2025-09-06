import numpy as np
from skimage import io
import matplotlib.pyplot as plt
from utils import (
    seed_everything, preprocess, compute_lrn, tvd
)

seed = 3407
data_path = "../Raw_SAR_Datasets/"

if __name__ == "__main__":
    seed_everything(seed)
    # Load and preprocess
    img1 = io.imread(data_path + 'Yellow_River_1.bmp').astype(np.float32)
    img2 = io.imread(data_path + 'Yellow_River_2.bmp').astype(np.float32)
    img1_proc = preprocess(img1)
    img2_proc = preprocess(img2)

    # Compute fused difference image
    diff_img = compute_lrn(img1_proc, img2_proc)
    if diff_img.ndim > 2:
        diff_img = diff_img.mean(axis=-1)

    diff_img_dn = tvd(diff_img)

    plt.figure(figsize=(12, 6))
    plt.subplot(121)
    plt.imshow(diff_img, 'gray')
    plt.axis('off')
    plt.subplot(122)
    plt.imshow(diff_img_dn, 'gray')
    plt.axis('off')
    plt.show()