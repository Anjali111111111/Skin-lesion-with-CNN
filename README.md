# Skin-lesion-with-CNN
#Overview
This project implements a deep learning technique for classifying skin lesions into seven different categories using convolutional neural networks. The project focuses on image classification of dermatological images from the ham10000 dataset, with the goal of achieving high accuracy and balanced performance across all classes.
#Dataset
The project uses a ham10000 dataset from kaggle containing approximately 10,015 dermatoscopic images of skin lesions. The dataset includes seven classes:
  Melanocytic nevi (nv)
  Melanoma (mel)
  Benign keratosis-like lesions (bkl)
  Basal cell carcinoma (bcc)
  Actinic keratoses (akiec)
  Vascular lesions (vasc)
  Dermatofibroma (df)
#Dataset Setup
Mounted Google Drive and extracted the HAM10000 dataset (archive.zip).
Combined metadata and image folders (HAM10000_images_part_1, HAM10000_images_part_2).
Dropped unnecessary columns (age, dx_type).
Mapped image_id to actual image paths and handled missing/invalid entries.

# Preprocessing & Label Encoding
Encoded diagnostic labels using LabelEncoder.
Normalized and resized all images to 224×224.
Split dataset into train (80%) and test (20%) with stratified sampling.

#. Exploratory Data Analysis (EDA)
Visualized class distribution to highlight dataset imbalance.
Extracted basic image statistics (intensity, RGB mean, area, aspect ratio).
Detected and removed outlier images using IQR method.

# Data Augmentation
Applied Albumentations for rich, realistic augmentations:
Horizontal/vertical flips, rotations, color jitter, blur, dropout.
Used stronger augmentation for minority classes to mitigate imbalance.

# Dataset & Sampler Creation
Built a custom SkinDataset class using PyTorch.
Implemented WeightedRandomSampler to ensure balanced class sampling during training.

# Model Architecture
Loaded pretrained ResNet-18 weights (resnet18-f37072fd.pth).
Replaced the final fully connected layer to output 7 classes.
Moved model to GPU for accelerated training.

# Training Setup
Loss function: CrossEntropyLoss with class weights.
Optimizer: Adam with lr=1e-4 and weight_decay=1e-4.
Trained for 50 epochs, recording loss and accuracy for both training and validation sets.

# Model Evaluation
Generated classification report and confusion matrix.
Visualized predictions for both dataset and external images.
Achieved strong generalization across lesion categories.

# Saving & Prediction
Saved model weights to Google Drive (skin_model_weights.pth).
Built utility functions for predicting both external images and dataset samples.
# Tech Stack
Python
PyTorch, Torchvision
Albumentations
OpenCV, Matplotlib, Seaborn
Google Colab for training environment
#Best Performance Achieved
Model: ResNet-18 (Torchvision)
Accuracy: 94%
#🚀 Key Features

✅ Balanced training with WeightedRandomSampler
✅ Outlier detection & removal for cleaner training data
✅ Strong & class-specific augmentations
✅ Transfer learning using ResNet-18
✅ GPU-accelerated training & inference
✅ End-to-end reproducible pipeline
#links 
https://drive.google.com/file/d/1oTS5ZS2QCjbSPeA6YRiaYOEAlqe308fY/view?usp=drive_link
https://drive.google.com/file/d/1Hpsgd3vE95rdAVeB086tbKH-OFpP8ofT/view?usp=sharing
