<div align="center">

# DiMAGE

### An interpretable multiscale graph model predicts immunotherapy response in intrahepatic cholangiocarcinoma from histopathology images

<p>
  <a href="https://github.com/panliangrui/DiMAGE/blob/main/LICENSE">
    <img alt="License" src="https://img.shields.io/badge/License-MIT-blue.svg">
  </a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-green.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-orange.svg">
  <img alt="Pathology" src="https://img.shields.io/badge/Computational%20Pathology-WSI-purple.svg">
  <img alt="Cancer" src="https://img.shields.io/badge/Cancer-iCCA-red.svg">
</p>

<p>
  <b>DiMAGE</b> is an interpretable multiscale graph-enhanced mixture-of-experts framework for predicting response to immune checkpoint inhibitor-based combination therapy in intrahepatic cholangiocarcinoma from pretreatment H&E whole-slide images.
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#workflow">Workflow</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#interpretability">Interpretability</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

Intrahepatic cholangiocarcinoma (iCCA) is an aggressive primary liver malignancy with heterogeneous responses to immune checkpoint inhibitor (ICI)-based chemoimmunotherapy. DiMAGE aims to support pretreatment patient stratification by learning response-associated histological and tumour microenvironmental phenotypes from routine haematoxylin and eosin (H&E)-stained whole-slide images (WSIs).

DiMAGE integrates three complementary pathological views:

| View | Representation | Biological meaning |
|---|---|---|
| Low-magnification tissue architecture | Tissue-level patch graph | Global tumour organization, stromal remodelling, necrosis distribution and regional tumour–microenvironment patterns |
| High-magnification local morphology | Local morphology patch graph | Fine-grained cellular morphology, tumour architecture and local pathological response |
| Cell-level tumour microenvironment | Cell spatial graph | Cell identity, cell state, spatial coordinates and cell–cell interactions within the tumour ecosystem |

The framework combines multiscale graph representations using graph neural networks, graph diffusion, Transformer-based global encoding, heterogeneity-aware pooling and an agreement–disagreement mixture-of-experts (MoE) fusion strategy.

---

## Workflow

<a href="https://github.com/panliangrui/DiMAGE/blob/main/figures/tu2.jpg">
  <img src="./figures/tu2.jpg" alt="DiMAGE workflow" width="100%">
</a>

<p align="center">
  <b>Figure 1. DiMAGE workflow.</b><br>
  Pretreatment H&E WSIs are converted into multiscale tissue representations and cell-level tumour microenvironment graphs for patient-level immunotherapy response prediction.
</p>

<a href="https://github.com/panliangrui/DiMAGE/blob/main/figures/tu8.jpg">
  <img src="./figures/tu8.jpg" alt="DiMAGE interpretability and biological validation" width="100%">
</a>

<p align="center">
  <b>Figure 2. Interpretability and biological validation.</b><br>
  Attention maps, high-attention regions, spatial tumour microenvironment analysis and virtual immune profiling are used to interpret model predictions.
</p>

---

## Highlights

- **Treatment-response prediction from routine pathology**  
  Predicts objective response to ICI-based combination therapy using pretreatment H&E WSIs.

- **Multiscale graph learning**  
  Models low-magnification tissue architecture, high-magnification local morphology and cell-level tumour microenvironment structure.

- **Cell-level TME modelling**  
  Uses nuclei segmentation, cell classification and spatial coordinates to construct cell-level tumour microenvironment graphs.

- **Adaptive evidence fusion**  
  Uses agreement–disagreement MoE fusion to integrate concordant and discordant information across pathological views.

- **Interpretable outputs**  
  Provides patient-level response probability together with attention heatmaps, high-attention patches, patch-removal analysis and spatial immune biomarker interpretation.

---

## Repository structure

```text
DiMAGE/
├── figures/
│   ├── tu2.jpg
│   └── tu8.jpg
├── Moldes/ or Models/
│   └── model definitions
├── Opt/
│   └── optimization utilities
├── train_abmil.py
├── train_ACMIL.py
├── train_c2aug.py
├── train_DGRMIL.py
├── train_DTFD.py
├── train_dsmil.py
├── train_ILRA.py
├── analyze_PDL1_high_low_failure_success_mIF_spatial.py
├── generate_significant_cell_spatial_TME_survival_curves.py
├── generate_significant_mIF_survival_curves.py
├── README.md
└── LICENSE
```

> The final DiMAGE training, graph-construction and feature-preprocessing scripts may be updated with the manuscript release. Please adapt the command paths below to the released file names in your local repository.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/panliangrui/DiMAGE.git
cd DiMAGE
```

### 2. Create a conda environment

```bash
conda create -n dimage python=3.10 -y
conda activate dimage
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available in the current release, install the core packages manually:

```bash
pip install numpy pandas scipy scikit-learn h5py tqdm matplotlib seaborn lifelines
pip install opencv-python openslide-python pillow einops timm transformers
pip install torch torchvision torchaudio
```

Recommended environment:

```text
OS: Linux
GPU: NVIDIA GPU with CUDA support
Python: >= 3.9
PyTorch: >= 2.0
```

---

## Data preparation

Each case should include pretreatment H&E-stained WSIs and a corresponding clinical label file.

A minimal label file should contain:

```csv
path,label,Fold
/path/to/case_001.svs,1,0
/path/to/case_002.svs,0,1
/path/to/case_003.svs,1,2
```

Suggested response-label definition:

| Label | Definition |
|---|---|
| 1 | Responder: complete response or partial response according to RECIST 1.1 |
| 0 | Non-responder: stable disease or progressive disease according to RECIST 1.1 |

Important rule:

```text
All WSIs from the same patient must remain in the same cross-validation fold to avoid patient-level data leakage.
```

---

## Feature extraction

DiMAGE uses multiview WSI representations:

| Feature type | Suggested source | Output |
|---|---|---|
| Low-scale patch embeddings | CONCH / CONCH v1.5 | `x_conch` |
| High-scale patch embeddings | Prov-GigaPath | `x_gigapath` |
| Cell-level TME features | CellViT-based nuclei segmentation and classification | `x_cell`, `cell_coords_xy`, `cell_meta` |

### Tissue segmentation and patch extraction

A WSI preprocessing toolkit such as TRIDENT can be used for tissue segmentation, patch coordinate extraction and feature extraction.

Example tissue segmentation:

```bash
python run_batch_of_slides.py \
  --task seg \
  --wsi_dir ./wsis \
  --job_dir ./processed \
  --gpu 0
```

Example patch extraction:

```bash
python run_batch_of_slides.py \
  --task coords \
  --wsi_dir ./wsis \
  --job_dir ./processed \
  --mag 20 \
  --patch_size 256 \
  --overlap 0
```

### CONCH feature extraction

```bash
python run_batch_of_slides.py \
  --task feat \
  --wsi_dir ./wsis \
  --job_dir ./processed \
  --patch_encoder conch_v1_5 \
  --mag 10 \
  --patch_size 512
```

Reference: [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5)

### Prov-GigaPath feature extraction

```bash
python run_batch_of_slides.py \
  --task feat \
  --wsi_dir ./wsis \
  --job_dir ./processed \
  --patch_encoder prov_gigapath \
  --mag 20 \
  --patch_size 256
```

Reference: [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath)

### Cell-level tumour microenvironment extraction

Cell-level tumour microenvironment graphs are constructed from nuclei instances, cell-type annotations and spatial coordinates generated from H&E WSIs.

Expected cell-level fields include:

```text
cell_type
cell_type_prob
cell_status
cell_patch_coordinates
cell_bbox
cell_edge_position
cell_area
cell_coords_xy
```

Reference: [CellViT](https://github.com/TIO-IKIM/CellViT)

---

## Graph construction

Each WSI is represented as a multiview graph object. The graph file can be saved in HDF5 format.

Expected HDF5 keys:

```text
x_conch              CONCH-derived patch embeddings
x_gigapath           GigaPath-derived patch embeddings
x_cell               cell-level features
edge_index_conch     tissue graph edges for CONCH patches
edge_index_gigapath  tissue graph edges for GigaPath patches
edge_index_cell      cell-level graph edges
coords_conch         spatial coordinates of CONCH patches
coords_gigapath      spatial coordinates of GigaPath patches
cell_coords_xy       spatial coordinates of cells
cell_meta            cell metadata
```

Graph construction includes:

- tissue-level K-nearest-neighbour graph construction;
- cell-level spatial graph construction;
- cell-level morphological similarity graph construction;
- coordinate normalization;
- numerical cleaning of NaN and infinite values;
- HDF5 storage for model training.

Example:

```bash
python constract_graph.py \
  --conch_dir ./features/conch \
  --gigapath_dir ./features/gigapath \
  --cell_dir ./features/cellvit \
  --output_dir ./graph_multi_view
```

---

## Quick start

### Train DiMAGE

```bash
python train_our_new.py \
  --dataset hnnh \
  --model our \
  --h5_root ./graph_multi_view \
  --cv_folds 5 \
  --num_classes 2 \
  --num_epochs 300 \
  --lr 3e-5 \
  --weight_decay 4e-3 \
  --hidden_dim 160 \
  --dropout 0.48 \
  --batch_size 1 \
  --accumulation_steps 4 \
  --gpu 0
```

Main training settings:

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | `3e-5` |
| Weight decay | `4e-3` |
| Maximum epochs | `300` |
| Batch size | `1` |
| Gradient accumulation | `4` |
| Checkpoint selection | Validation AUC |
| Early stopping | Enabled |
| EMA evaluation | Enabled |

### Train baseline models

```bash
python train_abmil.py --dataset hnnh --gpu 0
python train_dsmil.py --dataset hnnh --gpu 0
python train_ACMIL.py --dataset hnnh --gpu 0
python train_DGRMIL.py --dataset hnnh --gpu 0
python train_DTFD.py --dataset hnnh --gpu 0
python train_ILRA.py --dataset hnnh --gpu 0
python train_c2aug.py --dataset hnnh --gpu 0
```

---

## Evaluation

Recommended evaluation metrics:

| Metric | Purpose |
|---|---|
| AUC | Discrimination |
| AUPRC | Positive-class ranking under class imbalance |
| Accuracy | Overall classification correctness |
| Sensitivity | Responder detection |
| Specificity | Non-responder detection |
| PPV | Precision of predicted responders |
| NPV | Reliability of predicted non-responders |
| F1 score | Balanced classification performance |
| Calibration curve / Brier score | Probability reliability |
| Decision curve analysis | Potential clinical utility |

For external validation and prospective silent testing, the trained model should be applied without centre-specific retraining or threshold re-optimization.

---

## Reported performance

In the current manuscript version, DiMAGE achieved stable performance in retrospective development, multicentre external validation and prospective silent testing.

| Cohort / setting | AUC | AUPRC | Accuracy | Notes |
|---|---:|---:|---:|---|
| Five-fold cross-validation | 0.8505 ± 0.0279 | 0.6685 ± 0.0733 | 0.8217 | Development cohort |
| HCH external validation | 0.79 | 0.43 | 0.76 | Independent external cohort |
| CSU external validation | 0.76 | 0.56 | 0.82 | Independent external cohort |
| Prospective silent testing | 0.70 | 0.55 | 0.71 | Locked-model evaluation |

> Please update these values if the final manuscript or released checkpoint reports revised results.

---

## Interpretability

DiMAGE supports multiple interpretation strategies.

### Attention heatmaps

Attention maps highlight tissue regions that contribute to patient-level response prediction.

```bash
python generate_heatmap.py \
  --checkpoint ./checkpoints/best_model.pth \
  --h5_path ./graph_multi_view/example_case.h5 \
  --wsi_path ./wsis/example_case.svs \
  --output_dir ./heatmaps
```

### Patch-removal analysis

Patch-removal analysis tests whether high-attention regions functionally contribute to the model output.

```bash
python patch_removal.py \
  --checkpoint ./checkpoints/best_model.pth \
  --h5_path ./graph_multi_view/example_case.h5 \
  --strategy remove_top_attention \
  --output_dir ./patch_removal_results
```

### Spatial immune microenvironment analysis

The following scripts can be used to analyse response- and survival-associated spatial features:

```bash
python generate_significant_cell_spatial_TME_survival_curves.py
python generate_significant_mIF_survival_curves.py
python analyze_PDL1_high_low_failure_success_mIF_spatial.py
```

Example spatial biomarkers:

- tumour–inflammatory cell proximity;
- inflammatory–stromal coupling;
- tumour–necrosis proximity;
- kNN edge ratios between cell classes;
- connective density;
- tumour–stroma contact score.

### Virtual immune profiling

Virtual multiplex immunofluorescence-derived immune features can be generated using H&E-to-mIF modelling frameworks such as GigaTIME for downstream biological interpretation.

> Virtual immune profiling is used for biological interpretation only and is not used as a direct input for DiMAGE model training.

Reference: [GigaTIME](https://www.cell.com/cell/fulltext/S0092-8674(25)01312-1)

---

## Ablation experiments

Ablation experiments evaluate the contribution of each core component.

| Variant | Removed component | Purpose |
|---|---|---|
| Full DiMAGE | None | Complete multiscale graph-enhanced MoE framework |
| w/o cell graph | Cell-level TME graph | Tests the value of cell-level spatial microenvironment modelling |
| w/o low-scale branch | Low-magnification branch | Tests the contribution of global tissue architecture |
| w/o high-scale branch | High-magnification branch | Tests the contribution of local morphology |
| w/o MoE fusion | Agreement–disagreement MoE | Tests adaptive cross-view evidence fusion |
| w/o graph diffusion | Graph diffusion module | Tests neighbourhood-aware spatial propagation |
| w/o heterogeneity pooling | Mean/max/std heterogeneity pooling | Tests explicit modelling of intra-slide morphological heterogeneity |

Recommended reporting metrics:

```text
AUC, AUPRC, accuracy, sensitivity, specificity, PPV, NPV, F1 score, ΔAUC and ΔAUPRC.
```

---

## Dataset availability

Raw WSIs and clinical records cannot be publicly released because they contain sensitive patient information and are protected by institutional data-use agreements.

De-identified feature-level data or example files may be shared for academic use subject to institutional review board approval, data-use agreements and privacy protection policies.

For academic collaboration, please contact:

```text
Liangrui Pan
Email: lip141772@gmail.com
```

Please include the following information in your request:

```text
Name
Institution
Position
Research purpose
Requested data type
Data protection statement
```

---

## External resources

This project builds upon several publicly available computational pathology resources.

| Resource | Use in DiMAGE | Link |
|---|---|---|
| TRIDENT | WSI preprocessing, patching and feature extraction | https://github.com/mahmoodlab/TRIDENT |
| CONCH v1.5 | Patch-level histopathology representation | https://huggingface.co/MahmoodLab/conchv1_5 |
| Prov-GigaPath | Pathology foundation-model representation | https://huggingface.co/prov-gigapath/prov-gigapath |
| CellViT | Nuclei segmentation and classification | https://github.com/TIO-IKIM/CellViT |
| GigaTIME | Virtual immune profiling for interpretation | https://www.cell.com/cell/fulltext/S0092-8674(25)01312-1 |

Please follow the licenses and model-use agreements of each external resource.

---

## Citation

If you use DiMAGE in your research, please cite our paper:

```bibtex
@article{pan2026dimage,
  title   = {An interpretable multiscale graph model predicts immunotherapy response in intrahepatic cholangiocarcinoma from histopathology images},
  author  = {Pan, Liangrui and Zhang, Zhao and Nie, Chenchen and Yan, Yujie and Wu, Xiaoshuai and Li, Qiankun and Chen, Zhihong and Xiao, Desheng and Luo, Jia and Mao, Xianhai and Liang, Qingchun and Liu, Yang and Duan, Xiaohui},
  journal = {To be updated},
  year    = {2026}
}
```

---

## Contact

For questions about code, model implementation or data access:

```text
Liangrui Pan
Email: lip141772@gmail.com
```

---

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Disclaimer

DiMAGE is released for academic research use only. The model is not approved for clinical diagnosis, treatment selection or treatment decision-making. Any clinical use requires independent validation, regulatory approval and institutional authorization.
