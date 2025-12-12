# UNet Pet Segmentation

This project implements a **UNet** architecture from scratch to perform semantic segmentation on the **Oxford-IIIT Pet Dataset**.

It explores 4 different architectural and training variations:
1.  **MP + Tr + BCE**: Max Pooling + Transposed Conv + Binary Cross Entropy Loss
2.  **MP + Tr + Dice**: Max Pooling + Transposed Conv + Dice Loss
3.  **StrConv + Tr + BCE**: Strided Conv + Transposed Conv + Binary Cross Entropy Loss
4.  **StrConv + Ups + Dice**: Strided Conv + Upsampling + Dice Loss (**Best Model**)

## 📊 Results

Our experiments showed that **Dice Loss** significantly outperforms BCE Loss for this task.

| Configuration | Validation Dice Score |
| :--- | :--- |
| MP + Tr + BCE | ~0.54 |
| MP + Tr + Dice | ~0.65 |
| StrConv + Tr + BCE | ~0.58 |
| **StrConv + Ups + Dice** | **~0.65** |

*(Results based on 1 epoch of training for demonstration)*

## 🚀 Usage

### Installation
```bash
pip install -r requirements.txt
```

### Download Data
```bash
python download_data.py
```

### Train
To replicate the experiments:
```bash
python run_experiments.py
```
This will train all 4 variations and generate a comparison plot.

### Inference (Gradio App)
Launch the web interface to test the best trained model:
```bash
python app.py
```

## 📂 Project Structure
- `model.py`: UNet architecture definition (flexible building blocks).
- `utils.py`: Dataset loading and Dice Loss implementation.
- `train.py`: Single experiment training script.
- `run_experiments.py`: Orchestrator for all experiments.
- `app.py`: Gradio inference demo.

## 🎓 Dataset
[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) by Parkhi et al.
