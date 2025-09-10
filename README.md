# Fused Difference Image for Land Cover Change Detection
This project is influenced on the following research article:
>SAR Image Change Detection using LRN-SSARF
Based on: Mengting Yuan et al., IET Image Processing, 2024
Methodology: Weighted fusion of log-ratio, ratio, normalized ratio difference images
and optimized Random Forest via Sparrow Search Algorithm

For future reference, I decided to include test results below for the different methods used 
in this project.
---
# Otsu results
## Yellow River .bmp Format (Raw)
### TVD (D-lrn) + postp

![raw_yellow_river_tvd_postp](pred/raw_yellow_river_tvd_postp.png)

Accuracy:  94.91%
Precision: 89.93%
Recall:    80.92%
F1 Score:  85.19%
IoU:       74.20%
Confusion Matrix:
[[59624  1217]
 [ 2563 10869]]

## SRAD (im1, im2) + TVD (D-lrn) + postp
![raw_yellow_river_srad_tvd_postp](pred/raw_yellow_river_srad_tvd_postp.png)
Accuracy:  95.12%
Precision: 88.85%
Recall:    83.52%
F1 Score:  86.10%
IoU:       75.60%
Confusion Matrix:
[[59433  1408]
 [ 2213 11219]]

## SRAD (im1, im2) + postp

![raw_yellow_river_srad_tvd_postp](pred/raw_yellow_river_srad_tvd_postp.png)
Accuracy:  91.41%
Precision: 92.71%
Recall:    56.97%
F1 Score:  70.57%
IoU:       54.52%
Confusion Matrix:
[[60239   602]
 [ 5780  7652]]

# Random Forest + Otsu

## Yellow River .bmp Format (Raw)

### TVD (D-lrn) Only + postp

RF parameters: n_estimators=100, min_samples_leaf=1, random_state=0

![raw_yellow_river_tvd_rf_postp](pred/raw_yellow_river_tvd_rf_postp.png)

Accuracy:  94.91%
Precision: 89.93%
Recall:    80.90%
F1 Score:  85.17%
IoU:       74.18%
Confusion Matrix:
[[59624  1217]
 [ 2566 10866]]

### SRAD (im1, im2) + TVD (D-lrn) + postp

![raw_yellow_river_tvd_rf_postp](pred/raw_yellow_river_tvd_rf_postp.png)
Accuracy:  95.12%
Precision: 88.82%
Recall:    83.55%
F1 Score:  86.10%
IoU:       75.59%
Confusion Matrix:
[[59428  1413]
 [ 2210 11222]]



---
## Old Results - Yellow River .png Format (Other - notebook)

![mod_yellow_river_tvdx3_rf_postp](pred/mod_yellow_river_tvdx3_rf_postp.png)

Accuracy:  94.97%
Precision: 89.82%
Recall:    81.40%
F1 Score:  85.41%
IoU:       74.53%
Confusion Matrix:
[[59602  1239]
 [ 2498 10934]]


### bmp vs png

BMP files are sometimes known as “true images” because they render each individual pixel within the file. They don't compress automatically. This makes them large — a collection of BMP files will rapidly consume lots of memory and space. **PNG files display high-quality images, but unlike BMPs, they use compression**. - [adobe](https://www.adobe.com/creativecloud/file-types/image/comparison/bmp-vs-png.html#)
