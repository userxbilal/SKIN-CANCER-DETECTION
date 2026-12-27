# Skin Cancer Detection Using CNN

A university project that classifies dermoscopic images as **benign** (non-cancerous, label 0) or **malignant** (cancerous, label 1).

> **Medical disclaimer:** educational demonstration only, not a diagnostic device. See a qualified dermatologist for any skin concern.

**Objective:** train a lightweight CNN, evaluate it honestly and deploy it.
**Tools:** Python, TensorFlow/Keras, Streamlit, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Pillow.

## 1. Dataset
[Melanoma Skin Cancer Dataset of 10000 Images](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images) by Hasnain Javed: about 9,600 training and 1,000 test JPEG images.

1. Sign in to Kaggle, open the link and click **Download**.
2. Unzip. Expect `melanoma_cancer_dataset/` containing `train/` and `test/`, each with `benign/` and `malignant/`. Check this yourself.
3. Copy `train` and `test` into this project's `data/` folder:

```
data/train/benign     data/train/malignant
data/test/benign      data/test/malignant
```
If your names differ, rename them to match. Read the licence and usage terms on the Kaggle page; do not redistribute the images.

## 2. Files
| Path | Purpose |
|---|---|
| `model.py` | Settings, preprocessing, data loading, CNN |
| `train.py` | Trains and saves the model and charts |
| `evaluate.py` | Test-set metrics and confusion matrix |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Libraries |
| `.gitignore` | Keeps data and caches out of Git |
| `data/` | Dataset (you create it; not uploaded) |
| `models/` | `skin_cancer_model.keras` after training |
| `results/` | Charts and JSON results after training and evaluation |

## 3. How it works
**CNN:** filters scan the image and learn edges, colours, textures and shapes.

**Preprocessing** (same function for training and uploads): fix orientation, convert to RGB, resize to 224×224. The model itself scales pixels to 0–1. Unreadable files are skipped by `train.py`.

**Augmentation** (training only): horizontal flip, rotation, zoom, translation.

**Architecture:** 4 × (Conv2D + ReLU + MaxPooling) with 32, 64, 128, 128 filters → GlobalAveragePooling → Dense 128 → Dropout 0.4 → Sigmoid. Binary cross-entropy, Adam, batch 32, up to 30 epochs, EarlyStopping, ModelCheckpoint, class weights.

**Split:** the provided test set is kept. The training folder is split 85/15 into training and validation (roughly 77/14/9 overall, rather than 70/15/15). Exact duplicate files are removed. Near-duplicates or images of the same lesion or patient can still leak, because the code uses no such IDs.

## 4. Install and run
Use 64-bit **Python 3.12**.
```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
python train.py
python evaluate.py
streamlit run app.py
```

### Training output
Each epoch prints `loss`/`accuracy` (training) and `val_loss`/`val_accuracy` (validation). Loss should fall. If training keeps improving while validation worsens, the model is overfitting. The best model is saved to `models/skin_cancer_model.keras`. On a CPU, expect possibly several hours; this depends on processor, RAM, disk and epoch count. For a quick trial, set `EPOCHS = 2`, then restore 30.

### Evaluation
- **Accuracy:** share of all predictions that are right.
- **Precision:** of images called malignant, how many were. Low precision means false alarms.
- **Recall:** of malignant images, how many were found. Low recall means missed cancers, usually the costlier mistake.
- **F1:** balance of precision and recall.
- **Confusion matrix:** rows are actual classes, columns are predictions.

Do not tune the model repeatedly against the test score; use validation results.

## 5. Upload to GitHub
Check the model's size. GitHub's website accepts files up to 25 MB and Git up to 100 MB. This model should be only a few MB. Commit `models/` and `results/`, not `data/`. `results/samples.png` contains dataset images, so check the licence allows publishing it (or delete it).

Create an empty repository, then in this folder:
```
git init
git add .
git commit -m "Skin cancer CNN project"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
git push -u origin main
```
If the model ever exceeds 100 MB, use Git LFS (`git lfs install`, `git lfs track "*.keras"`, commit `.gitattributes`).

## 6. Deploy on Streamlit Community Cloud
1. Sign in at https://share.streamlit.io with GitHub.
2. Click **Create app**, choose the repository, branch `main`, file `app.py`.
3. In **Advanced settings**, select Python **3.12**.
4. Click **Deploy**. If it fails, read the logs. The model must be in the repository at `models/skin_cancer_model.keras`.

## 7. Limitations
Single dataset, small CNN trained from scratch, not clinically validated, scores are not calibrated probabilities, possible skin-tone and camera bias, cannot reject non-dermoscopic images.

## 8. Presentation checklist
- [ ] `train.py` and `evaluate.py` finished without errors
- [ ] Model and `results/` are on GitHub
- [ ] Deployed app opens and all five pages work
- [ ] Test-set images from both classes can be classified
- [ ] A broken file (text renamed to `.jpg`) shows an error
- [ ] You can explain recall, the confusion matrix and the limitations
- [ ] Screenshots saved as a backup
