import numpy as np
from skimage import io, morphology
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score

from anisotropic_diffusion import anisodiff as srad
from utils import (
    seed_everything, preprocess, compute_lrn, postprocess, print_results, tvd
)
import skfuzzy as fuzz

seed = 0
data_path = "../Raw_SAR_Datasets/"

if __name__ == "__main__":
    seed_everything(seed)
    # Load and preprocess
    img1 = io.imread(data_path + 'Yellow_River_1.bmp').astype(np.float32)
    img2 = io.imread(data_path + 'Yellow_River_2.bmp').astype(np.float32)
    gt = io.imread(data_path + 'Yellow_River_gt.bmp').astype(np.uint8)

    img1_proc = preprocess(img1)
    img2_proc = preprocess(img2)
    # img1_proc = srad(img1)
    # img2_proc = srad(img2)

    # Compute fused difference image
    diff_img = compute_lrn(img1_proc, img2_proc)

    diff_img = tvd(diff_img)
    # diff_img = srad(diff_img)

    # Fuzzy C-Mean (FCM)
    h, w = diff_img.shape
    flat = diff_img.flatten()[None, :]
    cntr, u, *_ = fuzz.cluster.cmeans(flat, c=2, m=2, error=0.00005, maxiter=1000)
    chg_cl = np.argmax(cntr)
    u_chg, u_unchg = u[chg_cl], u[1 - chg_cl]
    hc_chg, hc_unchg = u_chg > 0.9, u_unchg > 0.9
    uncertain = ~(hc_chg | hc_unchg)

    # Get classified pixels
    flat_r = flat.reshape(-1)
    ch_pixels = flat_r[hc_chg]
    un_pixels = flat_r[hc_unchg]
    uncertain_pixels = flat_r[uncertain]

    # Get relevant features from img1 that matches the certain features in the diff_image
    img1_proc_train = img1_proc.flatten()[hc_chg | hc_unchg]
    img2_proc_train = img2_proc.flatten()[hc_chg | hc_unchg]

    # A copy of the original for final image reconstruction
    binary_img = flat_r.copy()
    # Fill high confidence pixels. Changed pixels with 1 and unchanged with 0
    binary_img[hc_chg] = 1
    binary_img[hc_unchg] = 0

    # Get array indexes of uncertain pixels for final image assembly
    uncertain_indexes = np.where(uncertain)[0]

    ## Label Data
    ch_labeled = np.vstack((ch_pixels, np.ones(ch_pixels.shape[0])))
    unch_labeled = np.vstack((un_pixels, np.zeros(un_pixels.shape[0])))

    # Make balanced samples
    n = min(len(ch_labeled), len(unch_labeled))
    samples = np.hstack((ch_labeled[:n], unch_labeled[:n]))
    # labels = np.hstack((np.ones(n), np.zeros(n)))

    # Randomize the samples
    samples = np.column_stack(samples)
    np.random.shuffle(samples)
    samples = np.column_stack(samples)

    # Reshape to 1-D array for training and testing
    X = samples[0].reshape(-1, 1)
    y = samples[1].reshape(-1, 1)

    # Data Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    ## Test Training
    rf_classifier = RandomForestClassifier(n_estimators=1000, random_state=42)

    rf_classifier.fit(X_train, y_train.ravel())
    y_pred = rf_classifier.predict(X_test)

    accuracy = accuracy_score(y_test.ravel(), y_pred)
    classification_rep = classification_report(y_test.ravel(), y_pred)

    print("============ 80/20 Split Training ============")
    print(f"Accuracy: {accuracy:.2f}")
    print("\nClassification Report:\n", classification_rep)

    ## Cross Validation
    # print("============ Cross Validation ============")
    # scores = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42),
    #                          X,
    #                          y.ravel(),
    #                          cv=10,
    #                          scoring='accuracy',
    #                          verbose=1)
    #
    # print("Cross Val. Accuracy List:\n", scores)
    # print("Cross Val. Accuracy Mean:\n", scores.mean())

    ## Full Training
    print("============ Full Training ============")
    rf_classifier = RandomForestClassifier(n_estimators=1000, random_state=42)

    rf_classifier.fit(X, y.ravel())
    # Predict the values of uncertain pixels
    y_pred = rf_classifier.predict(uncertain_pixels.reshape(-1, 1))

    # Insert predicted values to construct the final image
    for i, v in zip(uncertain_indexes, y_pred):
        binary_img[i] = v

    print("============ Full Training Results ============")
    gt_mask = gt.astype(bool)

    # Flatten and compute metrics
    y_true = gt_mask.flatten()
    y_pred = binary_img.flatten()
    print_results(y_true, y_pred)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.title("Before Postprocessing")
    plt.subplot(121)
    plt.imshow(binary_img.reshape(h, w), 'gray')
    plt.axis('off')
    plt.subplot(122)
    plt.imshow(gt, 'gray')
    plt.axis('off')
    plt.show()

    # Postprocess and clean small objects
    pred_clean = morphology.remove_small_objects(binary_img.astype(bool), min_size=4)

    print("============ Postprocessing results ============")
    gt_mask = gt.astype(bool)
    # Flatten and compute metrics
    y_true = gt_mask.flatten()
    y_pred = pred_clean.flatten()
    print_results(y_true, y_pred)

    plt.figure(figsize=(12, 6))
    plt.title("After Postprocessing")
    plt.subplot(121)
    plt.imshow(pred_clean.reshape(h, w), 'gray')
    plt.axis('off')
    plt.subplot(122)
    plt.imshow(gt, 'gray')
    plt.axis('off')
    plt.show()