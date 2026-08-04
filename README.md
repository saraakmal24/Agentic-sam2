# SAM-Agent: A SAM 2.1-Based Agentic Framework for Explainable Velocity-Aware Surveillance

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3.1](https://img.shields.io/badge/PyTorch-2.3.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📖 About

Modern high-definition surveillance systems generate massive visual data daily, yet traditional models remain passive observers. They excel at pixel-level segmentation but fail to interpret complex behavioral context, creating a critical "Pixel-to-Action" gap. 

**SAM-Agent** is an autonomous cognitive surveillance framework designed to bridge this gap. By seamlessly integrating **Segment Anything Model 2.1 (SAM 2.1)** with advanced computational reasoning, it transforms passive video object segmentation into interpretable, actionable security intelligence. It operates as a unified pipeline that not only tracks objects but actively analyzes their kinematic behavior, explains its decisions, and generates structured reports.

## ✨ Key Features

*   🎯 **Perception Layer:** Zero-shot, spatio-temporal mask propagation using SAM 2.1 (Hiera-Tiny).
*   🧠 **Reasoning Layer:** Kalman-filtered kinematic analysis (velocity, acceleration, grid variance) with dynamic 3-sigma thresholding.
*    **Explainability Layer:** Transformer attention rollout with a novel quantitative **Focus Ratio** metric to verify attention alignment.
*   📝 **Communication Layer:** Deterministic, hallucination-free natural-language incident reporting.

## 📊 Performance & Results

Rigorously evaluated on the **Intel People Detection** and **UCSD Ped2** benchmarks, SAM-Agent demonstrates exceptional operational viability and cross-environment generalization:

| Metric | Intel People Detection | UCSD Ped2 |
| :--- | :---: | :---: |
| **F1-Score** | **0.9000** | **0.852** |
| **Precision** | 0.9000 | 0.924 |
| **Recall** | 0.9000 | 0.803 |
| **False Alarm Rate** | 0.53% | 4.88% |
| **AUC / AP** | - | 0.718 / 0.911 |

**System Efficiency:**
*   **Kinematic Jitter Reduction:** 70.85% (via Kalman state estimation)
*   **Processing Speed:** 2.28 iterations/second on NVIDIA Tesla T4
*   **XAI Focus Ratio:** 0.89 (Mean)

## 🏗️ Architecture

The SAM-Agent pipeline is modularized into four cognitive layers:

1.  **Perception:** Ingests video and generates pixel-accurate binary masks and confidence scores using SAM 2.1.
2.  **Reasoning:** Extracts centroids, applies Kalman filtering to smooth boundary noise, and computes a multivariate Z-score to detect anomalies.
3.  **Explainability:** Extracts internal Transformer attention weights to generate saliency heatmaps and calculates the Focus Ratio.
4.  **Communication:** Maps verified metadata into deterministic linguistic templates for operator-facing reports.

*(See the paper for the full mathematical formulation and Algorithm 1 pseudocode).*

## 🛠️ Installation

### Prerequisites
*   Python 3.10+
*   NVIDIA GPU with at least 12GB VRAM (Tested on Tesla T4 16GB)

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/SAM-Agent.git
cd SAM-Agent

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install SAM 2.1 (Follow official Meta instructions)
pip install git+https://github.com/facebookresearch/sam2.git
