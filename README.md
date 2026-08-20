# HSI Neural Network Classification

This project implements neural-network-based classification for hyperspectral imaging (HSI) data using Python, TensorFlow/Keras, NumPy, OpenCV, and scikit-learn.

The project was developed from a university lab in Biomedical Engineering and focuses on applying fully connected neural networks, 1D convolutional neural networks, and 3D convolutional neural networks to hyperspectral image data.

The goal is not to present a clinically validated model. The goal is to demonstrate a clean and structured deep-learning workflow for hyperspectral biomedical image classification.

## Project Overview

Hyperspectral imaging captures a spectrum for every pixel in an image. This makes it different from standard RGB imaging, because every spatial point contains many spectral bands instead of only three color channels.

In this project, hyperspectral image cubes are converted into supervised learning datasets. Two different input representations are used:

- Pixel-level spectral vectors for fully connected and 1D convolutional models
- Small spectral-spatial patches for 3D convolutional models

The project compares three neural-network approaches:

- Fully Connected Neural Network
- 1D Convolutional Neural Network
- 3D Convolutional Neural Network

## Key Features

- Loading hyperspectral .dat cube files
- Reading binary mask images for positive and negative regions
- Creating 2D spectral feature datasets
- Creating 3D spectral-spatial patch datasets
- Training a fully connected neural network
- Training a 1D CNN on spectral vectors
- Training a 3D CNN on spectral-spatial patches
- Evaluation using sensitivity, specificity, F1-score, ROC-AUC, and accuracy
- Clean command-line structure for reproducible execution
- GitHub-ready portfolio structure without uploading large private course data

## Technologies Used

- Python
- NumPy
- OpenCV
- scikit-learn
- TensorFlow
- Keras
- Matplotlib
- Hyperspectral image processing
- Neural networks
- Biomedical image analysis

## Dataset Notice

The original hyperspectral dataset is not included in this repository due to file size limitations and course data-sharing restrictions.

The repository keeps the expected folder structure using .gitkeep placeholder files.

Place the required local data files inside:

    data/

After preprocessing, generated files are saved locally inside:

    data_npz/
    data_3d_npz/
    preprocessed_data/

Large data files such as .dat, .npz, .npy, .pkl, .keras, or generated model files are intentionally excluded from version control.

## Project Structure

    hsi-neural-network-classification/
    ├── data/
    │   └── .gitkeep
    ├── data_npz/
    │   └── .gitkeep
    ├── data_3d_npz/
    │   └── .gitkeep
    ├── preprocessed_data/
    │   └── .gitkeep
    ├── models/
    │   └── .gitkeep
    ├── results/
    │   └── .gitkeep
    ├── src/
    │   └── hsi_neural_networks.py
    ├── utils/
    │   └── hypercube_data.py
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    └── LICENSE

## Installation

Clone the repository:

    git clone https://github.com/your-username/hsi-neural-network-classification.git
    cd hsi-neural-network-classification

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\activate

Activate it on macOS/Linux:

    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

## Usage

First, place the required hyperspectral .dat files and their corresponding mask images inside:

    data/

The helper file for reading hyperspectral cubes should be available as:

    utils/hypercube_data.py

Then prepare the 2D spectral dataset:

    python src/hsi_neural_networks.py prepare-2d

Train the fully connected neural network:

    python src/hsi_neural_networks.py train-fc --epochs 5 --batch-size 512

Train the 1D convolutional neural network:

    python src/hsi_neural_networks.py train-conv1d --epochs 5 --batch-size 512

Prepare 3D spectral-spatial patches:

    python src/hsi_neural_networks.py prepare-3d

Train the 3D convolutional neural network:

    python src/hsi_neural_networks.py train-conv3d --epochs 3 --batch-size 256

Generated metrics, predictions, and trained models are saved locally inside:

    results/
    models/
    preprocessed_data/

## Model Architectures

### Fully Connected Neural Network

The fully connected model uses spectral vectors as input. Each pixel is represented by its spectral bands and passed through dense layers for binary classification.

### 1D Convolutional Neural Network

The 1D CNN treats the spectral bands as a one-dimensional signal. Convolutional filters are applied across the spectral dimension to learn local spectral patterns.

### 3D Convolutional Neural Network

The 3D CNN uses small spectral-spatial patches. Each sample contains local spatial context and spectral information. This allows the model to learn from both neighboring pixels and spectral bands.

## Evaluation Metrics

The project evaluates classification performance using:

- Accuracy
- Sensitivity
- Specificity
- F1-score
- ROC-AUC
- Confusion matrix

These metrics are important for biomedical classification tasks because accuracy alone can be misleading, especially when the dataset is imbalanced.

## Reported Notebook Observations

The original lab notebook showed that the models did not produce strong classification performance in the tested configuration.

The fully connected and 1D convolutional models were close to random performance, with ROC-AUC values around 0.50.

The 3D convolutional model reached high validation accuracy in the notebook, but the ROC-AUC remained close to 0.50 and the model predicted only the negative class at the evaluated threshold.

This is an important result: high accuracy alone was not a reliable indicator of performance. The project therefore emphasizes proper biomedical evaluation metrics such as sensitivity, specificity, F1-score, and ROC-AUC.

## Important Limitation

This repository does not include the original dataset and therefore does not provide fully reproducible benchmark results by default.

The code is structured so that the pipeline can be executed when the required local hyperspectral data files are available.

## Why This Project Matters

This project demonstrates how neural networks can be applied to hyperspectral biomedical image classification.

It also highlights a realistic challenge in medical AI: a model may appear successful when looking only at accuracy, while more clinically relevant metrics reveal weak classification behavior.

For this reason, the project focuses not only on model implementation but also on careful evaluation and honest interpretation of results.

## Future Improvements

Possible next steps include:

- Handling class imbalance more carefully
- Adding class weights or focal loss
- Comparing patient-level and pixel-level splitting strategies
- Adding PCA or spectral band selection
- Improving 3D patch extraction efficiency
- Adding threshold optimization
- Adding visual prediction overlays
- Comparing neural networks with classical machine-learning models
- Creating a small public demo dataset for reproducible execution

## Repository Status

The project is prepared for portfolio presentation.

Large dataset files, generated .npz files, trained models, and course-restricted data are not included.

## Author

Biomedical Engineering Master's student with interests in medical imaging, hyperspectral imaging, computer vision, machine learning, neural networks, and medical device development.
