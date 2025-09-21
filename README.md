# Road Segmentation (U-Net & DeepLabv3)

This project demonstrates **road segmentation** using PyTorch.  
It contains both **inference with a pretrained DeepLabv3** model and **training a small U-Net** on a custom dataset.

---

## Project Structure

CITY/
├─ train/ # training dataset
│ ├─ img/ # RGB images
│ └─ label/ # binary masks (0=background, 1=road)
├─ val/ # validation dataset
│ ├─ img/
│ └─ label/
├─ out_train/ # training predictions & overlays (saved during training)
├─ out_val/ # validation predictions & overlays (saved during training)
└─ DeepLabv3.ipynb # Jupyter Notebook with all code

yaml
Kodu kopyala

---

## Requirements

- Python 3.10  
- PyTorch & torchvision  
- pillow, matplotlib, tqdm  

Install dependencies:

```bash
pip install torch torchvision pillow matplotlib tqdm
Dataset
The dataset should follow this folder structure:

css
Kodu kopyala
root/
  img/
    xxx.png
    yyy.png
  label/
    xxx.png   # single-channel mask, 0 or 1
    yyy.png
File names must match between img/ and label/.

Masks must be single-channel (grayscale) with 0 = background, 1 = road.

Training and validation data should be placed in CITY/train/ and CITY/val/.

Usage
Open the notebook:

bash
Kodu kopyala
jupyter notebook DeepLabv3.ipynb
Run the cells step by step:

Imports & setup
Load required libraries and helper functions.

Dataset loader
Uses RoadDataset (with images + labels) or RoadDatasetNoMask (for inference only).

python
Kodu kopyala
train_ds = RoadDataset("CITY/train", img_size=(512,256), aug=True)
val_ds   = RoadDataset("CITY/val",   img_size=(512,256), aug=False)
Pretrained DeepLabv3 (inference)
Quick test with pretrained DeepLabv3-ResNet50:

python
Kodu kopyala
import torchvision
model = torchvision.models.segmentation.deeplabv3_resnet50(weights="COCO_WITH_VOC_LABELS_V1")
model.eval()
Save predicted masks:

python
Kodu kopyala
from torchvision.utils import save_image
save_image(pred_mask, "out_val/sample_deeplab.png")
U-Net Mini (training)
Train a small U-Net on the binary dataset:

python
Kodu kopyala
model = UNetMini().to(DEVICE)
criterion = BCEDiceLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
Training loop logs loss and IoU for both training and validation.

Checkpoints and predictions are saved to out_train/ and out_val/.

Evaluation (IoU & mIoU)
After training, compute IoU and mean IoU:

python
Kodu kopyala
batch_iou = iou_score(logits, masks)
batch_miou = mean_iou_multiclass(logits_2c, masks_2d, num_classes=2)
Example output:

bash
Kodu kopyala
[Sample check] Batch IoU (fg): 0.71
[Sample check] Batch mIoU (bg+fg): 0.68
  sample1.png: mIoU=0.70
  sample2.png: mIoU=0.66
Outputs
out_train/ – predictions & overlays from training batches

out_val/ – predictions & overlays from validation batches

unetmini_best.pth – best model checkpoint

sample_miou_log.txt – per-sample IoU/mIoU scores

Notes
Use num_workers=0 in DataLoader for Jupyter or macOS to avoid multiprocessing issues.

For binary segmentation, IoU is calculated on the foreground (road).

For mean IoU (mIoU), both background and road are considered.