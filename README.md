# Cats vs Dogs Classification using SVM

This project classifies images as **Cat or Dog** using a **Support Vector Machine (SVM)**.

### How it works

* Images are resized and converted to grayscale.
* **HOG (Histogram of Oriented Gradients)** is used for feature extraction.
* Features are scaled using **StandardScaler**.
* **SVM** is used for Cat/Dog classification.
* A simple **Streamlit UI** allows users to upload an image and get a prediction.

### Tech Stack

* Python
* Scikit-learn
* Scikit-image
* Streamlit
* HOG + SVM

### Dataset

Kaggle Dogs vs Cats Dataset

### Run

```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```
