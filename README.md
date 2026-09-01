#  Road Crack Segmentation

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-green)
![Status](https://img.shields.io/badge/Status-Side_Project-yellow)



<img width="1919" height="630" alt="output2" src="https://github.com/user-attachments/assets/fdb388d3-d336-4e6e-b4f0-bdac67dab56c" />


##  About the Project

This is a personal **Computer Vision side project** aimed at detecting and segmenting cracks in asphalt road images. The goal was to move beyond simple classification and achieve precise pixel-level segmentation.

While this is a learning experiment to deepen my understanding of Deep Learning pipelines, the results demonstrate a robust capacity to identify fine structural damage even in noisy environments.

##  Objectives

* **Pixel-Level Accuracy:** Identify the exact shape of cracks, not just their presence.
* **High-Resolution Inference:** Solve the "resolution collapse" problem using a **Sliding Window** approach for large images.
* **Robustness:** Handle different asphalt textures and lighting conditions using Transfer Learning.

##  Tech Stack & Hardware

This project was developed and trained locally on a consumer-grade GPU.

* **Hardware:** NVIDIA RTX 3060 Ti (8GB VRAM) using CUDA acceleration.
* **Frameworks:** PyTorch, Segmentation Models PyTorch (SMP).
* **Image Processing:** OpenCV, Albumentations (for heavy data augmentation).
* **Visualization:** Matplotlib.

##  Model Architecture

We utilize a **U-Net++ (UnetPlusPlus)** architecture, which offers better skip connections than the standard U-Net, improving the recovery of fine details like thin cracks.

* **Encoder (Backbone):** `ResNet34` pre-trained on ImageNet. This allows the model to leverage learned feature extraction (edges, textures) from the start.
* **Loss Function:** Hybrid Loss combination:
    * `DiceLoss`: To optimize the overlap shape.
    * `BCELoss` (Binary Cross Entropy): To ensure pixel-wise classification accuracy.
* **Optimizer:** Adam with `ReduceLROnPlateau` scheduler to refine the learning rate dynamically when validation metrics stall.

##  Project Structure & Workflow

The codebase is modularized to separate data handling, training, and inference:

### 1. Data Pipeline (`src/dataset.py`)
* Implements a custom `torch.utils.data.Dataset`.
* **Smart Loading:** Automatically handles mixed formats (`.jpg` images with `.png` masks).
* **Cleaning:** Applies a binary threshold to masks during loading to eliminate JPG compression artifacts, ensuring pure binary (0/1) ground truth.

### 2. Augmentation (`src/augmentations.py`)
* Uses `Albumentations` library.
* **Training:** Applies random geometric transformations (rotations, flips) and pixel-level distortions (Gaussian noise, brightness contrast) to prevent overfitting.
* **Validation:** Strict resizing and normalization using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

### 3. Training Loop (`train.py`)
* Manages the training process with validation checks after every epoch.
* Implements **Early Stopping** to save the best model weights based on the Intersection over Union (IoU) score, preventing overtraining.

### 4. Inference (`predict.py`)
* **The Problem:** Resizing a 4K image to 320x320 destroys thin cracks, making them invisible to the AI.
* **The Solution:** Implements a **Sliding Window** technique.
    * The high-res image is sliced into overlapping tiles (patches) of 320x320.
    * Each tile is predicted individually.
    * The results are stitched back together, averaging the probabilities in overlapping areas to smooth out edges.
    * A final confidence threshold (e.g., > 0.65) filters out background noise.

##  Results

The model demonstrates decent performance on the validation set, effectively distinguishing cracks from the road surface in most test cases.

<img src="output/output1.png" width="800"/>
<img src="output/output2.png" width="800"/>
<img src="output/output3.png" width="800"/>
<img src="output/output4.png" width="800"/>


## How to Run 

If you want to test the detection on your own images **without training from scratch**:

0. **Environment Setup (Recommended)**
It is highly recommended to use **[Miniconda](https://docs.conda.io/en/latest/miniconda.html)** or a virtual environment to manage dependencies and avoid conflicts with your system Python.

   ```bash
   # Create a new environment with Python 3.9
   conda create -n road-crack python=3.9
   
   # Activate the environment
   conda activate road-crack
   ```

1.  **Install Dependencies:**
    ```bash
    pip install torch torchvision opencv-python albumentations segmentation-models-pytorch matplotlib tqdm
    ```

2.  **Get the Pre-trained Model:**
    * Download the trained weights (`best_model.pth`) from **https://drive.google.com/file/d/193Fyxss4hR3rt2_UV4-xzm3rNq9H783D/view?usp=drive_link**.

3.  **Configure & Run:**
    * Open `predict.py` in your code editor.
    * Update the `MODEL_PATH` variable.
    * Update the `IMAGE_PATH` variable with the path to the image you want to analyze.
    * Run the script:
        ```bash
        python predict.py
        ```
    * *The script will output the original image, the confidence heatmap, and the final detection overlay.*

## Dataset 

This project was trained using a combination of public research datasets to ensure robustness across different asphalt textures.

**1. CRACK500**
* **Description:** A large-scale dataset containing around 1000 images.
* * **Source:** https://www.kaggle.com/datasets/vangiap/crack500-dataset


**2. CFD (Crack Forest Dataset)**
* **Description:** A dataset focusing on urban road surface cracks with 118 annotated images, capable of reflecting general urban road conditions.
* * **Source:** https://github.com/cuilimeng/CrackForest-dataset


## Limitations

As a side project/learning experiment, this solution has known constraints:

1.  **Shadow Confusion:** Like many vision models, it sometimes struggles to distinguish between dark thin shadows (e.g., from tree branches) and actual cracks.
2.  **Generalization:** The model was trained on specific asphalt textures. It may perform poorly on concrete, cobblestone, or wet roads without further retraining.
3.  **False Positives:** Road markings (white lines) or sealed cracks (bitumen repairs) can sometimes be misclassified as active cracks.



---
