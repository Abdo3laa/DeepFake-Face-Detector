# Deepfake Image Detection

A computer-vision project that classifies face images as real or AI-generated. The pipeline uses CLIP ViT-B/32 image embeddings as features for an XGBoost classifier and provides a Flask web interface for image analysis.

## Pipeline

1. **Prepare data:** read images from separate real/ and fake/ folders, preprocess with CLIP's ViT-B/32 transform, and write embeddings in batches to a labeled CSV.
2. **Train:** split the embedding data with stratification, train an XGBoost binary classifier, report classification metrics, and save the classifier with its label encoder.
3. **Optional adaptation:** extend the existing XGBoost model using a new labeled embedding dataset.
4. **Deploy:** verify that an image contains a face, extract a CLIP embedding, classify it, and display the result in a Flask interface.

CLIP ViT-B/32 produces 512-dimensional image embeddings. The deployment face check uses OpenCV's Haar cascade; the full image is embedded for classification rather than cropping the detected face.

## Repository layout

    prepare_dataset.py          Batched CLIP embedding extraction
    train_model.py              Stratified XGBoost training and evaluation
    fine_tuning.py               Optional XGBoost adaptation
    requirements.txt             Dataset and training dependencies
    deployment/
      app.py                     Flask image upload and inference
      model.pkl                  Classifier and label encoder used by the app
      requirements.txt           Deployment dependencies
      static/                    UI assets and temporary uploads
      templates/index.html       Upload and results interface

The source image datasets and generated embedding CSVs are not stored in this repository.

## Setup

Use a virtual environment with Python 3.10 or newer.

    python -m venv .venv
    # Windows:
    .venv\Scripts\activate
    # macOS/Linux:
    source .venv/bin/activate
    python -m pip install -r requirements.txt

The project uses OpenAI CLIP's ViT-B/32 checkpoint, downloaded by the CLIP package on first use. GPU inference is used when CUDA is available; otherwise it runs on CPU.

## Prepare an embedding dataset

Arrange images by label:

    dataset/
      real/
      fake/

Then run from the repository root:

    python prepare_dataset.py --dataset /path/to/dataset

On Windows, use a quoted path such as:

    python prepare_dataset.py --dataset "C:\data\faces"

The script writes face_embeddings_clib_final.csv beside prepare_dataset.py by default. Override the destination with --output. Images are processed in small batches to limit memory use, and unreadable files are skipped and counted.

## Train the classifier

After embeddings have been prepared:

    python train_model.py

The training script uses a stratified 80/20 split with a fixed random seed, reports accuracy, precision, recall, F1, and a confusion matrix, then writes the model bundle to deepfake_xgb_model_clib_final.pkl and deployment/model.pkl. The class-imbalance weight is calculated from the encoded class counts.

## Optional adaptation

Prepare a separate dataset with the same real/ and fake/ structure and create its embedding CSV:

    python prepare_dataset.py --dataset /path/to/new-data --output face_embeddings_fine_tuning.csv
    python fine_tuning.py

The adaptation script continues training the existing XGBoost booster and saves the resulting bundle to deployment/model.pkl. It adapts the classifier to the new embeddings; it does not fine-tune CLIP.

## Run the web application

Install the deployment dependencies and start the app:

    python -m pip install -r deployment/requirements.txt
    python deployment/app.py

Open http://127.0.0.1:5000. The upload interface accepts JPG, JPEG, PNG, and WebP images up to 8 MB. Uploaded previews are removed by a browser-issued DELETE request after the image loads. Set FLASK_SECRET_KEY in the environment for a stable session secret; debug mode is off by default.

The real-class probability threshold defaults to 0.45 and can be configured with REAL_THRESHOLD. The application selects the probability column from the label encoder's class mapping rather than assuming a fixed class order.

## Reported result and reproducibility

The project resume reports 88.3% accuracy on an evaluation involving a reported 450K+ image corpus. The repository training script evaluates a stratified random holdout from the supplied embedding CSV. The exact dataset version, deduplication procedure, and saved evaluation output are not included, so the number should be treated as a project-reported result rather than an independently reproduced benchmark.

For stronger evaluation, split by source dataset, identity, or generator where applicable. A random image-level split can overstate generalization when related images appear in both train and test sets. Report class-wise precision/recall, ROC-AUC, the decision threshold, and the test split alongside accuracy.

## Limitations

- The current classifier operates on individual images and does not analyze video.
- Face validation relies on a Haar cascade and can miss profiles, occlusions, or low-quality faces.
- Predictions can be sensitive to image source and generator distribution.
- Uploaded images are temporarily served for preview; deletion depends on the browser's cleanup request completing.
- Results depend on the data split, label quality, and threshold. Use the model as an experiment, not as proof of authenticity.

## Technologies

Python, PyTorch, OpenAI CLIP, XGBoost, scikit-learn, OpenCV, Flask, Pillow, and joblib.
