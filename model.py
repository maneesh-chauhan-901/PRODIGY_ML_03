import cv2
import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog

# Short configuration variables
MAX_IMG = 1000  # Default small dataset size to run fast
IMG_SZ = (128, 128)

# Paths
BASE_DIR = Path(__file__).parent
TRAIN_DIR = BASE_DIR / "train" / "train"
MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "svm_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

def get_hog(img_path):
    """Extract HOG features from a single image."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, IMG_SZ)
        h = hog(resized, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm="L2-Hys")
        return h
    except Exception as e:
        print(f"Error {img_path}: {e}")
        return None

def load_data():
    """Load and balance training dataset."""
    print("Loading data...")
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training path not found: {TRAIN_DIR}")
    
    cats, dogs = [], []
    for f in TRAIN_DIR.glob("*.jpg"):
        if f.name.startswith("cat"):
            cats.append(str(f))
        elif f.name.startswith("dog"):
            dogs.append(str(f))
            
    if not cats and not dogs:
        raise FileNotFoundError("No cat/dog images found.")
        
    print(f"Found cats: {len(cats)}, dogs: {len(dogs)}")
    
    # Balance and select small dataset
    n_class = MAX_IMG // 2
    np.random.seed(42)
    
    # Shuffle lists and select up to n_class
    np.random.shuffle(cats)
    np.random.shuffle(dogs)
    
    cats = cats[:min(n_class, len(cats))]
    dogs = dogs[:min(n_class, len(dogs))]
    
    # Create paths and labels
    paths = cats + dogs
    labels = [0] * len(cats) + [1] * len(dogs)
    
    # Extract features
    X, y = [], []
    for path, label in zip(paths, labels):
        h = get_hog(path)
        if h is not None:
            X.append(h)
            y.append(label)
            
    return np.array(X), np.array(y)

def train(X, y):
    """Split, scale, and train SVC."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    
    print("Training SVM...")
    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf.fit(X_train, y_train)
    
    # Basic evaluation
    train_acc = clf.score(X_train, y_train)
    val_acc = clf.score(X_val, y_val)
    print(f"Train Accuracy: {train_acc*100:.2f}%")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    
    return clf, scaler

def save_model(clf, scaler):
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Saved model and scaler.")

def load_saved_model():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError("Model files not found. Train first.")
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

def predict_image(path, clf, scaler):
    h = get_hog(path)
    if h is None:
        return None
    scaled = scaler.transform([h])
    pred = clf.predict(scaled)[0]
    probs = clf.predict_proba(scaled)[0]
    
    return {
        "prediction": int(pred),
        "class_name": "Cat" if pred == 0 else "Dog",
        "confidence": float(max(probs) * 100),
        "cat_probability": float(probs[0] * 100),
        "dog_probability": float(probs[1] * 100),
    }

def main():
    try:
        X, y = load_data()
        clf, scaler = train(X, y)
        save_model(clf, scaler)
        print("Completed successfully!")
    except Exception as e:
        print(f"Training failed: {e}")

if __name__ == "__main__":
    main()
