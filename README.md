# Pokemon Fusion Image Autoencoder

A deep learning project implementing a Convolutional Autoencoder with knowledge distillation for Pokemon fusion image representation learning and classification.

## 🎯 Project Overview

This project was developed for a Machine Learning course competition (CS 360, Spring 2025) focused on representation learning. The goal was to build an autoencoder that could:
- Compress high-dimensional Pokemon fusion images into efficient latent representations
- Reconstruct images with minimal information loss
- Enable downstream classification tasks through learned features

**Competition Results:**
- **Ranking**: Top 25% of class
- **Final Score**: 500 (lower is better)
- **Linear Probing Accuracy**: ~7% on 170-class classification

## 📊 Dataset

- **Images**: 18,900 Pokemon fusion images (128×128×3 RGB)
- **Classes**: 170 different Pokemon type combinations
- **Task**: Learn compressed representations that balance reconstruction quality and classification accuracy

## 🏗️ Architecture

### Model Design
- **Base Architecture**: Convolutional Autoencoder with knowledge distillation
- **Encoder**: Progressive downsampling with Conv2d layers (3→64→128→256 channels)
  - Conv2d(3, 64, kernel_size=3, stride=2, padding=1) + ReLU
  - Conv2d(64, 128, kernel_size=3, stride=2, padding=1) + ReLU
  - Conv2d(128, 256, kernel_size=3, stride=1, padding=1) + ReLU
- **Latent Space**: 128 channels × 8×8 spatial dimensions = 8,192-dimensional vectors
  - Quantization: Conv2d(256, 256, kernel_size=1) for mean extraction
- **Decoder**: Progressive upsampling with ConvTranspose2d layers
  - Post-quantization Conv2d(128, 256, kernel_size=1)
  - Conv2d(256, 128, kernel_size=3, stride=1, padding=1) + ReLU
  - ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1) + ReLU
  - ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1) + Sigmoid

### Training Strategy
**Two-Stage Knowledge Distillation:**
1. **Teacher Model**: Trained with skip connections for maximum reconstruction quality
   - Larger architecture with residual pathways
   - Focuses on learning robust feature representations
2. **Student Model**: Lighter architecture learning from teacher's outputs
   - Achieves comparable performance with fewer parameters
   - Optimized for inference speed and model size constraints (≤50M parameters)
   - Uses distillation loss to mimic teacher's latent representations

## 🔧 Technical Implementation

### Loss Functions
- **MSE Loss**: Pixel-level reconstruction accuracy
  ```python
  mse = F.mse_loss(x, x_recon, reduction='mean')
  ```
- **SSIM Loss**: Structural similarity preservation
  - Gaussian window (size=11)
  - Constants: C1=0.01², C2=0.03²
  - Weight: 0.5 (configurable)
  ```python
  ssim_loss = 1 - ssim_fn(x, x_recon)
  total_loss = mse + 0.5 * ssim_loss
  ```
- **Distillation Loss**: Student model mimics teacher predictions
  ```python
  mimicry_loss = F.mse_loss(student_latent, teacher_latent)
  ```

### Optimization
- **Optimizer**: Adam with adaptive learning rate
  - Typical learning rate: ~1e-4 to 1e-3
- **Learning Rate Scheduler**: ReduceLROnPlateau
  - Mode: 'min' (reduce on loss plateau)
  - Factor: 0.5 (halve learning rate)
  - Patience: 8 epochs
- **Regularization**: Early stopping
  - Patience: 12 epochs without improvement
  - Monitors validation loss
- **Data Loading**: 
  - Multi-worker parallel loading (num_workers=2)
  - pin_memory optimization for efficient CPU-to-GPU transfer
  - Batch size: 128 images per iteration

### Data Augmentation

**Teacher Model (Strong Augmentation):**
- Random horizontal flips (p=0.5)
- Random affine transformations (degrees=2, translate=0.05, scale=(0.95, 1.05))
- Color jittering (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
- Random erasing (p=0.3, scale=(0.02, 0.15))

**Student Model (Light Augmentation):**
- Random horizontal flips (p=0.2)
- Color jittering (brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01)

## 📈 Evaluation Metrics

The competition used a composite scoring function:

```
Score = Reconstruction MSE / Linear Probing Accuracy
```

- **Reconstruction MSE**: Measures image reconstruction quality (lower is better)
- **Linear Probing Accuracy**: Tests classification performance on learned latent features (170 classes)
- **Lower score is better** (minimize reconstruction error while maximizing classification accuracy)

## 💻 Tech Stack

- **Framework**: PyTorch
- **Compute**: Google Colab with A100 GPU
  - Training time: ~3 hours for full pipeline
  - Inference time: ~20 seconds on test set
- **Libraries**: 
  - NumPy (metrics computation)
  - Matplotlib (visualization)
  - PIL (image processing)
- **Development**: Jupyter Notebooks for experimentation

## 📁 Project Structure

```
pokemon-autoencoder-competition/
├── notebooks/
│   ├── version4_new.ipynb     # Main training notebook
│   └── demo.ipynb             # Starter code and examples
├── src/
│   └── model.py               # Model architecture definition
├── data/
│   ├── train.npz              # Training data (not tracked)
│   └── label2type.txt         # Class label mappings
├── models/                    # Saved model checkpoints (not tracked)
│   ├── teacher.pt             # Teacher model weights
│   ├── student_checkpoint.pt  # Student model checkpoint
│   └── checkpoint.pt          # Final submission model
├── final_competition.pdf      # Competition specification
└── README.md
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install torch torchvision numpy matplotlib pillow
```

### Training the Model

1. **Upload your data** to Google Colab or local environment
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. **Open** `notebooks/version4_new.ipynb`

3. **Configure** file paths and hyperparameters
   ```python
   SEED = 42  # For reproducibility
   batch_size = 128
   num_epochs = 50
   early_stopping_patience = 12
   ```

4. **Run** the notebook cells sequentially:
   - Data loading and augmentation setup
   - Teacher model training
   - Student model training with distillation
   - Evaluation and visualization

### Model Inference

```python
from src.model import Model
import torch

# Load trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Model(input_channels=3, latent_channels=128).to(device)
model.load_state_dict(torch.load('checkpoint.pt'))
model.eval()

# Encode image to latent representation
with torch.no_grad():
    latent = model.encode(image)  # Returns mean of latent distribution
    
    # Reconstruct image
    reconstruction = model.decode(latent)
```

### Code Example: Custom Dataset

```python
from torch.utils.data import Dataset
import numpy as np

class CustomDataset(Dataset):
    def __init__(self, npz_path, transform=None):
        npz_data = np.load(npz_path)
        self.images = npz_data["images"]  # (N, 3, 128, 128), uint8
        self.labels = npz_data["labels"]  # (N,), int64
        self.transform = transform
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            # Convert to PIL for torchvision transforms
            image = Image.fromarray(image.transpose(1, 2, 0))
            image = self.transform(image)
            
        return image, label
```

## 📚 Key Learnings

- **Knowledge Distillation**: Effective technique for model compression while maintaining performance. Student model achieves ~95% of teacher's reconstruction quality with fewer parameters.

- **Multi-Objective Optimization**: Balancing MSE and SSIM losses requires careful weight tuning. SSIM weight of 0.5 provided good balance between pixel accuracy and perceptual quality.

- **Encoder-Decoder Training**: Proper architecture design with progressive channel expansion (64→128→256) is crucial for stable latent space learning and hierarchical feature extraction.

- **Data Augmentation**: Critical for generalization on limited dataset size (18,900 images). Strong augmentation for teacher model improves robustness.

- **Optimization Strategies**: Combining learning rate scheduling (ReduceLROnPlateau) and early stopping prevents overfitting while ensuring convergence within 50 epochs.

- **Reproducibility**: Setting fixed random seed (SEED=42) and using deterministic CUDA operations ensures consistent results across runs.

## 🎓 Course Information

- **Course**: CS 360 - Machine Learning
- **Semester**: Spring 2025
- **Institution**: New York University Shanghai
- **Competition Type**: Kaggle-style class competition with hidden test set

## 📄 License

This project is for educational purposes as part of coursework.

## 👤 Author

**Yayun Zhou (Joyce)**
- NYU Shanghai, Computer Science, Class of 2027
- [GitHub](https://github.com/Yayun-Zhou)

## 🙏 Acknowledgments

- Course instructor and TAs for competition design
- Google Colab for providing free GPU resources
- PyTorch community for excellent documentation

---
Note: Training data is not included in this repository due to size constraints and course policy.