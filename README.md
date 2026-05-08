# Eye Disease Classifier

## Project Overview
This project is a Computer Vision application designed to classify retinal eye scans (such as fundus images) into **HEALTHY** or **INFECTED** (specifically targeting Diabetic Retinopathy). 

It was developed as a Computer Vision course project to demonstrate the practical application of deep learning models and image preprocessing techniques in the medical domain. The project provides both a baseline command-line interface (CLI) and a fully interactive Graphical User Interface (GUI).

## Features
- **Graphical User Interface:** Built with `tkinter`, allowing users to easily upload and classify eye scans without interacting with the terminal.
- **State-of-the-Art Deep Learning:** Utilizes a **Vision Transformer (ViT)**, replacing traditional Convolutional Neural Networks (CNNs) for superior image classification performance.
- **Automated Image Preprocessing:** Automatically handles resizing, normalization, and tensor conversion required by the neural network.
- **Asynchronous Model Loading:** The heavy deep learning model is downloaded and loaded in a background thread to keep the UI responsive.

## Technologies Used
- **Python:** The core programming language.
- **Hugging Face `transformers`:** Used to load the pretrained Vision Transformer model and its corresponding image processor.
- **PyTorch (`torch`):** The deep learning backend executing the model inferences.
- **OpenCV (`cv2`) & Pillow (`PIL`):** Used for reading, converting color spaces, and resizing the input images.
- **Tkinter:** Standard Python GUI library used for the desktop application.

## How It Works (Computer Vision Pipeline)

### 1. Image Acquisition
The user uploads an eye scan (typically a JPEG or PNG) via the UI. The image is read into memory using Pillow (or OpenCV in the CLI version) and converted to standard RGB format.

### 2. Image Preprocessing
Before the image can be fed into the neural network, it must be preprocessed. The app uses the `google/vit-base-patch16-224` image processor which performs the following:
- **Resizing & Cropping:** The image is scaled and center-cropped to exactly `224x224` pixels.
- **Normalization:** Pixel values are scaled and standardized (using ImageNet mean and standard deviation) to match the distribution the model was originally trained on.
- **Patch Extraction (ViT Specific):** Because this is a Vision Transformer, the `224x224` image is split into a grid of `16x16` pixel patches. These patches are flattened and linearly projected into sequence embeddings (similar to how words are fed into a text transformer like ChatGPT).

### 3. Model Inference
The preprocessed image tensor is passed into the `Kontawat/vit-diabetic-retinopathy-classification` model.
- This model is a Vision Transformer that has been fine-tuned specifically on a Diabetic Retinopathy medical dataset.
- The self-attention layers within the ViT analyze the relationships between different patches of the eye scan, learning to identify visual biomarkers of disease (such as microaneurysms, hemorrhages, or exudates).
- The model outputs a probability score across different severity classes (e.g., Normal, Mild, Moderate, Severe, Proliferative).

### 4. Classification & Post-Processing
The system parses the prediction with the highest confidence:
- If the model predicts "Normal" or "No DR" (Class 0), the UI maps this to a **HEALTHY** diagnosis and displays it in green.
- If the model predicts any level of disease severity, the UI maps this to an **INFECTED** diagnosis, displaying the specific severity level and the confidence percentage in red.

## How to Run the Application

### Prerequisites
Make sure you have installed all required dependencies:
```bash
pip install -r requirements.txt
pip install torch torchvision transformers
```

### Running the GUI
To launch the interactive desktop application:
```bash
python eye_classifier_ui.py
```
*Note: The first time you run this, it will download the pre-trained Vision Transformer model (~330MB) securely from the Hugging Face Hub.*

### Running the CLI (Baseline Keras Version)
If you prefer the command-line interface using the baseline Keras MobileNetV2 architecture:
```bash
python eye_classifier.py path/to/your/image.jpg
```
