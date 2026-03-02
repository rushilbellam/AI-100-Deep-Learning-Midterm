
# AI 100 – Deep Learning Midterm Project

## Project Overview
This project implements a Convolutional Neural Network (CNN) to classify handwritten digits using the MNIST dataset.

## Dataset
- MNIST handwritten digits
- 60,000 training images
- 10,000 test images
- 28x28 grayscale images

## Model Architecture
- Conv2D (32 filters)
- MaxPooling
- Conv2D (64 filters)
- MaxPooling
- Dense (128 units)
- Softmax Output (10 classes)

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run training:
   python train.py

## Expected Results
- ~98–99% test accuracy
- Accuracy and loss plots saved as PNG files
- Confusion matrix saved as PNG

## Author
Rushil Bellamkonda
