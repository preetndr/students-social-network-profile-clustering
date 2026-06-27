<div align="center">

# 🎓 Student Social Network Profile Clustering

<br>

<a href="https://students-social-network-profile-clustering.streamlit.app/">
  <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit" />
</a>
<a href="https://github.com/preetndr/students-social-network-profile-clustering">
  <img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github" />
</a>

<br><br>

<img src="https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python" />
<img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?style=flat-square&logo=scikitlearn" />
<img src="https://img.shields.io/badge/Unsupervised-Clustering-yellow?style=flat-square" />
<img src="https://img.shields.io/badge/Streamlit-Deployed-red?style=flat-square&logo=streamlit" />
<img src="https://img.shields.io/badge/Status-Production%20Ready-success?style=flat-square" />

</div>

### AI-Driven Market Segmentation using Dimensionality Reduction and K-Means

A production-ready unsupervised machine learning pipeline that segments a massive dataset of high school social media profiles into distinct subcultures using Principal Component Analysis (PCA) and K-Means clustering.

<br>

**🔗 Live Application**<br>
👉 [Launch Streamlit App](https://students-social-network-profile-clustering.streamlit.app/)

**📊 Dataset Source**<br>
👉 [Students Social Network Profile Clustering](https://www.kaggle.com/datasets/zabihullah18/students-social-network-profile-clustering/data)
<br>

---

# ✨ Project Overview

This project presents a complete end-to-end unsupervised machine learning workflow for discovering hidden social structures within a demographic dataset. By analyzing thousands of student profiles based on their age, friends, and text-based keywords, the pipeline groups individuals into distinct social personas.

The system combines:

* Demographic data preprocessing and scaling
* Dimensionality reduction using PCA to compress sparse text features
* Comprehensive evaluation of K-Means, Hierarchical, and DBSCAN algorithms
* Mathematical cluster profiling to identify real-world personas
* Production deployment with Streamlit and Joblib

The final model is deployed as an interactive web application featuring custom CSS styling and real-time inference mapping to predict user social clusters on the fly.

---

# 🖥️ Application Preview

<div align="center">

<img src="screenshot.png" width="950" alt="Student Profile Clustering Streamlit Application">

<br>
<br>

<i>Interactive ML-powered student segmentation interface deployed with Streamlit.</i>

</div>

The deployed Streamlit application provides a highly customized, interactive interface. Users input demographic details and select matching social media keywords, and the trained machine learning pipeline instantly categorizes them into one of five distinct social personas.

---

# 🎯 Problem Statement

In targeted marketing, sociology, and behavioral analytics, understanding large populations requires segmenting individuals into distinct groups based on shared interests and habits. When dealing with highly sparse, overlapping behavioral data (like text keywords), linear segmentation becomes mathematically impossible.

The objective of this project is to build an unsupervised machine learning pipeline capable of cutting through the geometric noise of sparse behavioral data, finding the natural boundaries between different social groups, and assigning highly accurate, deployable personas.

---

# 🧠 Machine Learning Workflow

## 1. Data Collection

The dataset consists of high school student social network (SNS) profiles, capturing both basic demographics and the frequency of 36 specific keywords used in their posts.

* Total Observations: ~30,000 Student Profiles
* Target Classes: Unsupervised (Discovered 5 Clusters)
* Feature Space: 4 Demographic Features + 36 Binary Keyword Features

Dataset Metrics:
* Demographics: Age, Graduation Year, Gender, Number of Friends
* Keywords: Sports (`football`, `basketball`), Fashion (`mall`, `shopping`), Extracurriculars (`band`, `music`), etc.

---

## 2. Unsupervised Preprocessing & Dimensionality Reduction

Behavioral text data is inherently sparse and overlapping (a "sports" kid still listens to "music"). Standard clustering fails under the "Curse of Dimensionality."

To solve this, the pipeline utilizes a strict architecture:
* **Standard Scaling:** Normalizing age and friend counts to prevent larger numerical values from dominating the distance metrics.
* **PCA (Principal Component Analysis):** Compressed the 36 sparse keyword columns down to 10 dense principal components, removing geometric noise and dramatically boosting algorithm stability.

---

<br>

# 🤖 Algorithms Evaluated & The DBSCAN Trap

Three distinct clustering algorithms were rigorously tested using Silhouette Scores to determine cohesion and separation.

| Model | Silhouette Score | Status |
| :--- | :--- | :--- |
| **Hierarchical (Agglomerative)** | 0.102 | Highest Static Score |
| **K-Means (with PCA)** | 0.083 | **Selected for Deployment** |
| DBSCAN | 0.660* (Failed) | Over-merged / Cluster Skewness |

### The DBSCAN Density Trap
While DBSCAN reported an artificially high score of 0.66, label inspection revealed extreme **Cluster Skewness**. The algorithm suffered from over-merging, collapsing over 80% of the dataset into a single megacluster (Cluster 0) while labeling the rest as noise. It was discarded for failing to produce actionable segmentation.

### Final Selected Model: K-Means with PCA
While Hierarchical Clustering achieved the highest valid static score, it lacks a `.predict()` method for unseen data. Therefore, **K-Means with PCA** was selected as the optimal choice for real-time inference and deployment in the Streamlit application. 

*(Note: The global Silhouette ceiling for this specific, highly overlapping behavioral dataset is mathematically ~0.15).*

---

<br>

# 👥 Cluster Profiling (The 5 Personas)

By aggregating the means of the original features assigned to each mathematical cluster, the algorithm successfully identified 5 distinct high school subcultures:

1. **🎵 The Mainstream:** The general student body with moderate engagement across standard keywords and average friend counts.
2. **👑 The Popular Kids:** Massive outliers in social connectivity (averaging 113+ friends) with high engagement in almost all social activities (`dance`, `shopping`).
3. **🏆 The Athletes:** Defined by extreme spikes in sports keywords (`football`, `baseball`) and very low usage of fashion/appearance terms.
4. **🛍️ The Trendsetters:** Highly appearance and trend-focused, showing the highest metric spikes for `hair`, `mall`, and `shopping`.
5. **🎓 The Seniors:** Older demographics (averaging 18.5 years old) with generally lower keyword engagement across the board.

---

<br>

# 🚀 Streamlit Deployment

The complete pipeline (Preprocessor -> PCA -> K-Means) was serialized using `joblib` and deployed through a fully custom Streamlit application.

### Application Features

* **Zero-Leakage Inference:** The serialized `.pkl` file natively handles all scaling, encoding, and PCA transformations for new user inputs.
* **Persona Mapping:** Translates raw mathematical cluster integers (0-4) directly into descriptive user personas.
* **Custom UI/UX:** Fully overhauled CSS featuring center-aligned layouts, glowing hover animations, and dynamic custom-colored multiselect tags.

---

<br>

# 🛠️ Tech Stack

## Machine Learning & Math
* Scikit-learn (K-Means, PCA, Pipelines)
* Pandas & NumPy
* Joblib (Serialization)

## Deployment & Frontend
* Streamlit
* Custom CSS / JavaScript Injection

## Development
* Python 3.11
* Jupyter Notebook

---

<br>

# 📂 Repository Structure

~~~text
students-social-network-profile-clustering/
│
├── .gitignore
├── README.md
├── app.py
├── notebook.ipynb
├── clusterer.pkl
├── screenshot.png
└── requirements.txt
~~~

---

<br>

# ⚡ Installation

## Clone Repository

~~~bash
git clone https://github.com/preetndr/students-social-network-profile-clustering.git
cd students-social-network-profile-clustering
~~~

## Install Dependencies

~~~bash
pip install -r requirements.txt
~~~

## Run Streamlit Application

~~~bash
streamlit run app.py
~~~

<div align="center">

---

### ⭐ If you found this project interesting, consider starring the repository.

</div>