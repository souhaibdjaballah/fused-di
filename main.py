import numpy as np
from skimage import io
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu
from sklearn.ensemble import RandomForestClassifier

from anisotropic_diffusion import anisodiff as srad
from utils import (
    seed_everything, preprocess, compute_lrn, postprocess, print_results
)

seed = 3407
data_path = "../Raw_SAR_Datasets/"

if __name__ == "__main__":
    seed_everything(seed)
    # Load and preprocess
    img1 = io.imread(data_path + 'Yellow_River_1.bmp').astype(np.float32)
    img2 = io.imread(data_path + 'Yellow_River_2.bmp').astype(np.float32)
    gt = io.imread(data_path + 'Yellow_River_gt.bmp').astype(np.uint8)

    # img1_proc = preprocess(img1)
    # img2_proc = preprocess(img2)
    img1_proc = srad(img1)
    img2_proc = srad(img2)

    # Compute fused difference image
    diff_img = compute_lrn(img1_proc, img2_proc)

    # diff_img = tvd(diff_img)

    # Binary mask with Otsu Threshold
    th = threshold_otsu(diff_img)
    binary = diff_img > th

    # Balanced sampling for RF training
    coords_pos = np.column_stack(np.nonzero(binary))
    coords_neg = np.column_stack(np.nonzero(~binary))
    np.random.shuffle(coords_pos)
    np.random.shuffle(coords_neg)

    n = min(len(coords_pos), len(coords_neg), 1000)
    samples = np.vstack((coords_pos[:n], coords_neg[:n]))
    labels = np.hstack((np.ones(n), np.zeros(n)))

    np.random.shuffle(samples)
    X_train = np.array([[diff_img[r, c]] for r, c in samples])
    y_train = np.array([binary[r, c] for r, c in samples])

    # Train RF and predict full image
    rf = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=1,
        random_state=0
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(diff_img.reshape(-1, 1)).reshape(diff_img.shape)

    # Postprocess and clean small objects
    pred_clean = postprocess(pred)

    plt.figure(figsize=(12, 6))
    plt.subplot(121)
    plt.imshow(pred_clean, 'gray')
    plt.axis('off')
    plt.subplot(122)
    plt.imshow(gt, 'gray')
    plt.axis('off')
    plt.show()

    gt_mask = gt.astype(bool)

    # Flatten and compute metrics
    y_true = gt_mask.flatten()
    y_pred = pred_clean.flatten()
    print_results(y_true, y_pred)