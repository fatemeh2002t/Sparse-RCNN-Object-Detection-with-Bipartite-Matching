# Sparse R-CNN: End-to-End Object Detection via Iterative Set Prediction

This repository features a complete, modern object detection pipeline developed in PyTorch, inspired by the **Sparse R-CNN** paradigm. Traditional object detectors rely heavily on dense anchor boxes and non-maximum suppression (NMS) post-processing. This pipeline shifts that approach to a sparse, set-based framework. It leverages a fixed number of learnable bounding box proposals and learnable proposal features, optimizing predictions through iterative refinement heads and an exact bipartite matching constraint via the Hungarian algorithm.

---

## 📑 Repository Structure
* `dataset.py` / Data Blocks: Synthetic multi-class geometric shape generator using OpenCV, custom data batch handling (`collate_fn`), and bounded ground-truth mappings.
* `model.py` / Architecture Blocks: Multi-layer CNN backbone linked with a global image embedding channel, learnable Dynamic Heads, and multi-step iterative refinement loops.
* `loss.py` / Optimization Blocks: Set-based Hungarian matcher engine paired with a combined Multi-class Focal Classification and Bounding Box L1 regression loss function.
* `README.md`: Technical documentation, architectural blueprints, and performance evaluation analysis.

---

## 📊 Module 1: Synthetic Dataset & Structural Collate Pipeline

### 📌 Pipeline Overview
To benchmark the sparse set prediction mechanics, a custom geometric generation environment is engineered using OpenCV. The dataset maps three classes of foreground shapes onto localized multi-object scenes.

### ⚙️ Technical Implementation Details
* **Geometric Generation:** Draws random shapes (circles, squares, triangles) with shifting colors, dimensions ($20$ to $40$ pixels), and coordinates within a fixed canvas space ($128 \times 128 \times 3$).
* **Dynamic Collate Structure:** Traditional data loaders require matching input tensor dimensions. Because each image contains a variable number of bounding boxes ($1$ to $3$ targets), a custom `collate_fn` handles uneven arrays by zipping shapes into list-wrapped torch tensors.
* **Data Splitting:** Data is partitioned into a training set (900 samples) and a testing pool (100 samples) to ensure proper statistical verification bounds.

---

## 🏗️ Module 2: Sparse R-CNN Architectural Framework

The architecture is built over three main structural blocks designed to work completely without hand-crafted anchor boxes.

### 1. Feature Extraction Backbone
Maps raw images ($3 \times 128 \times 128$) down to localized deep feature tokens ($128 \times 16 \times 16$) using a 3-layer Convolutional Network with repetitive down-sampling convolutions ($Stride=2$, $Padding=1$) and rectified linear activations (`ReLU`).

### 2. Global Embedding conditioned Dynamic Head
Instead of examining thousands of image pixels, the network initializes exactly **20 learnable proposal boxes** ($xywh$) and **20 learnable proposal features** ($128$-dimensions) as model parameters (`nn.Parameter`).
* **Collapse Prevention:** To stop proposals from collapsing to background layers, the feature map passes through an `AdaptiveAvgPool2d((1,1))` and a dense feedforward layer to create a global image vector.
* **Feature Fusion:** The global image vector is repeated and fused directly with the learnable proposal features through a non-linear combination layer, yielding robust class logits and box coordinates.

### 3. Iterative Refinement Head (3-Step Loop)
Extracted boxes undergo a 3-stage polishing pipeline to optimize boundary limits:
* **Simplified ROIAlign:** Maps box coordinates onto feature maps, cropping and pooling segments to a strict size ($7 \times 7$) using adaptive max pooling.
* **Dynamic Interaction:** The pooled features are flattened and fused with the current proposal vectors.
* **Delta Progression:** The network calculates changes ($\Delta$) to update the bounding boxes step-by-step, stabilizing convergence and enforcing strict boundary checks using max/min clamping logic.

---

## 🎯 Module 3: Bipartite Matching & Loss Optimization

### 📌 The Hungarian Matcher Engine
Traditional models assign targets based on high IoU thresholds. Sparse R-CNN views this as a **Set Prediction Problem**. It pairs the 20 predicted outputs with the true bounding boxes using the Hungarian algorithm (`linear_sum_assignment`), minimizing a joint cost matrix:

$$\text{Cost} = \lambda_{\text{cls}} \times \text{Cost}_{\text{cls}} + \lambda_{\text{box}} \times \text{Cost}_{\text{L1}}$$

* **Classification Cost:** Calculated directly as negative log probability over class channels.
* **Regression Cost:** Evaluated using the L1 distance between normalized coordinate spaces ($[0, 1]$) to bypass scale differences.

### 🛠️ Optimization Objectives
* **Multi-Class Focal Loss:** Applied across all 20 query slots using standard hyperparameters ($\alpha = 0.25$, $\gamma = 2.0$) to handle the severe foreground-background imbalance caused by un-matched queries.
* **L1 Box Regression Loss:** Applied strictly to matched prediction-target pairs to rapidly shrink spatial coordinate discrepancies.

---

## 📈 Empirical Evaluation & Visualization Analysis

The architecture converges smoothly over 40 training epochs using the Adam optimizer ($lr = 5\times 10^{-5}$), yielding high Mean Average Precision (**mAP@0.5**) across geometric test sets.

### 💡 Architectural Deep-Dive: Proposal Progression
* **Proposals BEFORE Training:** Bounding box suggestions are highly scattered and image-agnostic, distributed randomly across the canvas.
* **Proposals AFTER Training:** The model aligns its learnable coordinate parameters to match typical shape regions, clustering targets around true object boundaries. Unmatched queries are assigned to the background with low confidence scores, removing the need for a separate Non-Maximum Suppression (NMS) layer.

---

## ⚙️ Requirements & Environment Setup
Configure the environment using the following analytical frameworks:
```bash
pip install numpy matplotlib opencv-python scipy torch