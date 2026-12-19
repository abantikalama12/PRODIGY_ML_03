# Task 03: Cat vs Dog Image Classification using SVM

ProDigy Infotech Machine Learning Internship

## Objective
Classify images of cats and dogs using a Support Vector Machine (SVM).

## Dataset
[Dogs vs. Cats (Kaggle)](https://www.kaggle.com/c/dogs-vs-cats/data)
The dataset is not included in this repository. Add it to your Kaggle notebook as input.

## Method
- 1,200 images were used (600 cats and 600 dogs), split 80% for training and 20% for testing (240 test images).
- Each image was converted into 2,048 features using a **ResNet50** network pretrained on ImageNet.
- An **RBF-kernel SVM** was trained on these features, with feature scaling.
- C and gamma were chosen by 3-fold cross-validation (best: C = 10, gamma = 0.0001).

## Results
| Model | Features | Test accuracy |
|---|---|---|
| SVM (first version) | HOG (edges and shapes) | 72.5% |
| **SVM (final)** | **ResNet50 features** | **98.75%** |

The final model classified 237 of 240 test images correctly.

| | Precision | Recall |
|---|---|---|
| Cat | 1.00 | 0.97 |
| Dog | 0.98 | 1.00 |

### Confusion matrix
![Confusion matrix](confusion_matrix.png)

### Sample predictions
![Sample predictions](sample_predictions.png)

## Notes
- Better features mattered more than a more complex classifier: moving from HOG to pretrained ResNet50 features raised accuracy from 72.5% to 98.75%.
- The last sample image is labelled "cat" in the dataset but shows a dog. The model predicted "dog", so it is counted as an error even though the label is wrong.
- Only a subset of the full dataset (25,000 images) was used. Using more images could improve the results further.

## How to run
```
pip install numpy torch torchvision scikit-learn matplotlib pillow tqdm joblib
```
Open `task-03-cats-dogs-svm.ipynb` on Kaggle, add the Dogs vs. Cats data as input, turn Internet on (to download the pretrained weights), and run all cells.
