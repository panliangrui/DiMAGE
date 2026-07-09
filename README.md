DiMAGE
An interpretable multiscale graph model predicts immunotherapy response in intrahepatic cholangiocarcinoma from histopathology images
<div align="center">
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)
</div>
Overview
DiMAGE is an interpretable multiscale graph-enhanced mixture-of-experts framework for predicting response to immune checkpoint inhibitor (ICI)-based combination therapy in intrahepatic cholangiocarcinoma (iCCA) using pretreatment H&E whole-slide images (WSIs).
The framework integrates three complementary pathological views:
Low-magnification tissue architecture
Captures global tumour organization, stromal remodeling, necrosis distribution and regional tumour–microenvironment patterns.
High-magnification local morphology
Captures fine-grained cellular morphology and local pathological structures.
Cell-level tumour microenvironment graph
Models cell identity, cell states, spatial coordinates and cell–cell interactions.
DiMAGE combines multiscale graph representations through graph neural networks, graph diffusion, Transformer-based global encoding, heterogeneity-aware pooling and an agreement–disagreement mixture-of-experts (MoE) fusion strategy.
---
Workflow
<p align="center">
<img src="figures/tu2.jpg" width="900">
</p>
Overview of the DiMAGE framework. Pretreatment H&E WSIs are converted into multiscale tissue representations and cell-level tumour microenvironment graphs for patient-level immunotherapy response prediction.
<p align="center">
<img src="figures/tu8.jpg" width="900">
</p>
Interpretability and biological validation. Attention maps, high-attention regions, spatial tumour microenvironment analysis and virtual immune profiling are used to interpret model predictions.
---
Repository Structure
```text
DiMAGE/
├── figures/
│   ├── tu2.jpg
│   └── tu8.jpg
├── datasets_csv/
├── models/
├── scripts/
├── train_our_new.py
├── constract_graph.py
├── requirements.txt
└── README.md
```
---
Installation
```bash
git clone https://github.com/panliangrui/DiMAGE.git
cd DiMAGE

conda create -n dimage python=3.10 -y
conda activate dimage

pip install -r requirements.txt
```
Recommended environment:
Linux
NVIDIA GPU with CUDA support
Python >=3.9
PyTorch >=2.0
---
Data Preparation
The original WSIs and clinical information contain patient privacy information and are not publicly released.
Only de-identified feature-level data or processed files may be shared under approved data-access procedures.
Each case requires:
```text
WSI image (.svs/.tif)
clinical label file
patient identifier
response label
```
All WSIs from the same patient must remain in the same cross-validation fold to avoid patient-level leakage.
---
Feature Extraction
DiMAGE uses foundation-model-based pathological representations.
Tissue preprocessing
We recommend TRIDENT for WSI tissue segmentation and patch extraction.
Example:
```bash
python run_batch_of_slides.py \
 --task seg \
 --wsi_dir ./wsis \
 --job_dir ./processed \
 --gpu 0
```
Patch extraction:
```bash
python run_batch_of_slides.py \
 --task coords \
 --wsi_dir ./wsis \
 --job_dir ./processed \
 --mag 20 \
 --patch_size 256
```
---
CONCH feature extraction
Low-scale pathological representations are extracted using CONCH/CONCHv1.5.
```bash
python run_batch_of_slides.py \
 --task feat \
 --patch_encoder conch_v1_5
```
Reference:
https://huggingface.co/MahmoodLab/conchv1_5
---
Prov-GigaPath feature extraction
High-resolution morphological representations are extracted using Prov-GigaPath.
```bash
python run_batch_of_slides.py \
 --task feat \
 --patch_encoder prov_gigapath
```
Reference:
https://huggingface.co/prov-gigapath/prov-gigapath
---
Cell-level tumour microenvironment extraction
Cell-level information is obtained through nuclei segmentation and classification.
Cell-level features include:
cell type
cell probability
cell morphology
spatial coordinates
cell-state information
local neighbourhood relationships
Example:
```bash
python scripts/run_cellvit.py \
 --wsi_dir ./wsis \
 --output_dir ./cell_features
```
Reference:
https://github.com/TIO-IKIM/CellViT
---
Graph Construction
Each patient is represented by multiview graph data:
```text
x_conch
x_gigapath
x_cell
edge_index_conch
edge_index_gigapath
edge_index_cell
cell_coordinates
cell_metadata
```
Graph construction includes:
tissue-level KNN graphs
cell morphology similarity graphs
spatial cell neighbourhood graphs
coordinate normalization
feature cleaning
Example:
```bash
python constract_graph.py
```
---
Model Training
DiMAGE is trained using patient-level five-fold cross-validation.
Example:
```bash
python train_our_new.py \
 --dataset hnnh \
 --model our \
 --cv_folds 5 \
 --num_epochs 300 \
 --lr 3e-5 \
 --gpu 0
```
Main settings:
```text
Optimizer: AdamW
Learning rate: 3e-5
Weight decay: 4e-3
Epochs: 300
Batch size: 1
Early stopping: enabled
```
---
Evaluation
Recommended metrics:
AUC
AUPRC
Accuracy
Sensitivity
Specificity
PPV
NPV
F1 score
Calibration curve
Decision curve analysis
Example:
```bash
python scripts/evaluate.py
```
---
Interpretability Analysis
Attention heatmaps
```bash
python scripts/interpretation/generate_heatmap.py
```
Patch-removal analysis
```bash
python scripts/interpretation/patch_removal.py
```
Spatial immune microenvironment analysis
DiMAGE identifies response-associated spatial biomarkers, including:
tumour–immune proximity
immune–stromal interaction
tumour–necrosis spatial relationships
cell neighbourhood patterns
Virtual immune profiling
Virtual multiplex immunofluorescence features can be generated for downstream biological interpretation.
Important:
```text
Virtual immune profiling is used for biological interpretation only.
It is not used as a direct input for DiMAGE training.
```
---
Ablation Experiments
The following variants are evaluated:
```text
Full DiMAGE
w/o cell graph
w/o low-scale branch
w/o high-scale branch
w/o MoE fusion
w/o graph diffusion
w/o heterogeneity pooling
```
All ablation experiments use identical patient-level folds and training settings.
---
Dataset Availability
Raw WSIs and clinical records cannot be publicly released because of privacy restrictions.
Requests for academic collaboration can be sent to:
```text
Liangrui Pan
lip141772@gmail.com
```
---
Citation
```bibtex
@article{pan2026dimage,
 title={An interpretable multiscale graph model predicts immunotherapy response in intrahepatic cholangiocarcinoma from histopathology images},
 author={Pan, Liangrui and Zhang, Zhao and Nie, Chenchen and Yan, Yujie and Wu, Xiaoshuai and others},
 year={2026}
}
```
---
License
MIT License
This repository is intended for academic research use only.
The model should not be used for clinical decision-making without independent validation and regulatory approval.
