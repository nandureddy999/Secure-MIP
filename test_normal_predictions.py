import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import cv2
from src.integration.saud_best_classifier import SaudBestClassifier

def test():
    clf = SaudBestClassifier()
    norm_dir = 'data/raw/chest_xray/test/NORMAL'
    files = [os.path.join(norm_dir, f) for f in os.listdir(norm_dir)[:8]]
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        res = clf.predict(img)
        print(f"{os.path.basename(f):25s} | Prob: {res['pneumonia_probability']:.4f} | Pred: {res['prediction']}")

    pneu_dir = 'data/raw/chest_xray/test/PNEUMONIA'
    files_p = [os.path.join(pneu_dir, f) for f in os.listdir(pneu_dir)[:8]]
    print("-" * 50)
    for f in files_p:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        res = clf.predict(img)
        print(f"{os.path.basename(f):25s} | Prob: {res['pneumonia_probability']:.4f} | Pred: {res['prediction']}")

if __name__ == "__main__":
    test()
