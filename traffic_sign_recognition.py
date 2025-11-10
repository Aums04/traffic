# =============================================================================
# AI-Powered Traffic Sign Recognition
# =============================================================================
# This script trains a Convolutional Neural Network (CNN) to classify images
# of traffic signs from the German Traffic Sign Recognition Benchmark (GTSRB)
# dataset. It uses TensorFlow and a pre-trained EfficientNetB0 model for
# transfer learning.
#
# To run this script:
# 1. Install the required packages:
#    pip install -r requirements.txt
# 2. Run the script from your terminal:
#    python traffic_sign_recognition.py
#
# The script will:
# - Download and preprocess the GTSRB dataset.
# - Define and train a model using transfer learning.
# - Evaluate the model's performance.
# - Launch a Gradio web interface for interactive predictions.
# =============================================================================

# ===========================
# 0) Setup & Environment
# ===========================
import os
import shutil
import zipfile
import pandas as pd
from pathlib import Path
import urllib.request
import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import gradio as gr

# Define root directories for the project, data, and models
PROJECT_ROOT = Path("./gtsrb_project")
DATA_ROOT = PROJECT_ROOT / "data"
MODEL_ROOT = PROJECT_ROOT / "models"
# Create these directories if they don't already exist
for p in [PROJECT_ROOT, DATA_ROOT, MODEL_ROOT]:
    p.mkdir(parents=True, exist_ok=True)

# (Optional) You can set this to a path on your system to persist models/artifacts.
# For example, on Google Colab, you might mount Google Drive.
DRIVE_PROJECT = None # Example: Path("/content/drive/MyDrive/GTSRB_Colab")
if DRIVE_PROJECT:
    DRIVE_PROJECT.mkdir(parents=True, exist_ok=True)

print("Project folders ready:", PROJECT_ROOT)

# ===========================
# 1) Get GTSRB (download if not present)
#    We'll pull: training images, test images, and test ground-truth CSV.
# ===========================
data_root = DATA_ROOT
extracted_top = data_root / "GTSRB"  # Expected top-level after unzip

def unzip_to_data(zip_path: Path, dest=data_root):
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest)
    print(f"Extracted {zip_path.name} -> {dest}")

train_zip_url = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip"
test_zip_url = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip"
gt_zip_url = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip"

# Clean up any previous extraction of the GTSRB dataset to ensure fresh data
if extracted_top.exists():
    print(f"Removing existing extraction directory: {extracted_top}")
    shutil.rmtree(extracted_top)

# --- Training ZIP ---
local_train_zip = data_root / "GTSRB_Final_Training_Images.zip"
if not local_train_zip.exists():
    print("Downloading training images (≈ 550MB)…")
    urllib.request.urlretrieve(train_zip_url, str(local_train_zip))
unzip_to_data(local_train_zip)

# --- Test ZIP ---
local_test_zip = data_root / "GTSRB_Final_Test_Images.zip"
if not local_test_zip.exists():
    print("Downloading test images…")
    urllib.request.urlretrieve(test_zip_url, str(local_test_zip))
unzip_to_data(local_test_zip)

# --- Test GT ZIP ---
local_gt_zip = data_root / "GTSRB_Final_Test_GT.zip"
if not local_gt_zip.exists():
    print("Downloading test ground-truth CSV…")
    urllib.request.urlretrieve(gt_zip_url, str(local_gt_zip))
unzip_to_data(local_gt_zip)

print("\nTop-level contents of data:")
for item in data_root.iterdir():
    print(" -", item)

train_ppm_dir = data_root / "GTSRB" / "Final_Training" / "Images"
test_ppm_dir = data_root / "GTSRB" / "Final_Test" / "Images"
gt_csv_path = data_root / "GT-final_test.csv"

assert train_ppm_dir.exists(), f"Missing training dir: {train_ppm_dir}"
assert test_ppm_dir.exists(), f"Missing test dir: {test_ppm_dir}"
assert gt_csv_path.exists(), f"Missing test GT CSV: {gt_csv_path}"

# ===========================
# 1.5) Convert PPM -> PNG (mirror class folders for train; flat for test)
# ===========================
png_train_root = data_root / "GTSRB_PNG" / "Train" / "Images"
png_test_root = data_root / "GTSRB_PNG" / "Test" / "Images"

for d in [png_train_root, png_test_root]:
    if d.exists():
        print(f"Removing existing PNG directory: {d}")
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

total_train_ppm = 0
class_dirs = sorted([p for p in train_ppm_dir.iterdir() if p.is_dir()], key=lambda x: x.name)
for class_dir in class_dirs:
    dest_class = png_train_root / class_dir.name
    dest_class.mkdir(parents=True, exist_ok=True)
    for ppm_path in class_dir.glob("*.ppm"):
        total_train_ppm += 1
        with Image.open(ppm_path) as im:
            im.convert("RGB").save(dest_class / f"{ppm_path.stem}.png", format="PNG")

print(f"Converted TRAIN PPM -> PNG: {total_train_ppm} images under: {png_train_root}")

total_test_ppm = 0
for ppm_path in test_ppm_dir.glob("*.ppm"):
    total_test_ppm += 1
    with Image.open(ppm_path) as im:
        im.convert("RGB").save(png_test_root / f"{ppm_path.stem}.png", format="PNG")

print(f"Converted TEST PPM -> PNG: {total_test_ppm} images under: {png_test_root}")

# ===========================
# 2) Build tf.data Datasets (train/val from train; test from CSV)
# ===========================
IMG_SIZE = 128
BATCH = 64
SEED = 1337
VAL_SPLIT = 0.15
AUTOTUNE = tf.data.AUTOTUNE

trainval_root = png_train_root

expected_class_dirs = [f"{i:05d}" for i in range(43)]
found_class_dirs = sorted([d.name for d in trainval_root.iterdir() if d.is_dir()])
assert found_class_dirs == expected_class_dirs, \
    f"Unexpected class folders in {trainval_root}.\nGot: {found_class_dirs[:5]}...\nExpected: {expected_class_dirs[:5]}..."

print(f"Creating training dataset from: {trainval_root}")
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    trainval_root,
    labels="inferred",
    label_mode="categorical",
    validation_split=VAL_SPLIT,
    subset="training",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
)

print(f"Creating validation dataset from: {trainval_root}")
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    trainval_root,
    labels="inferred",
    label_mode="categorical",
    validation_split=VAL_SPLIT,
    subset="validation",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
assert NUM_CLASSES == 43, "Expected 43 classes for GTSRB."

print("Calculating class weights for balanced training...")
train_count_per_class = np.zeros(NUM_CLASSES, dtype=np.int64)
for _, labels in train_ds.unbatch():
    idx = np.argmax(labels.numpy())
    train_count_per_class[idx] += 1

classes_idx = np.arange(NUM_CLASSES)
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes_idx,
    y=np.repeat(classes_idx, train_count_per_class)
)
class_weights = {i: float(w) for i, w in enumerate(class_weights_array)}
print("Computed class weights (sample for first 5 classes):")
print(dict(list(class_weights.items())[:5]))

train_ds = train_ds.cache().shuffle(2048, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

print(f"Creating test dataset from: {png_test_root} with labels from {gt_csv_path}")
gt_df = pd.read_csv(gt_csv_path, sep=";")

test_image_paths = [str(png_test_root / f) for f in gt_df["Filename"]]
test_labels_int = gt_df["Class"].astype(int).tolist()

def _load_and_preprocess_image(image_path_tensor, label_int_tensor):
    img = tf.io.read_file(image_path_tensor)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    label_one_hot = tf.one_hot(label_int_tensor, NUM_CLASSES)
    return img, label_one_hot

test_ds = tf.data.Dataset.from_tensor_slices(
    (tf.constant(test_image_paths, dtype=tf.string),
     tf.constant(test_labels_int, dtype=tf.int32)))

test_ds = test_ds.map(_load_and_preprocess_image, num_parallel_calls=AUTOTUNE)
test_ds = test_ds.batch(BATCH).prefetch(AUTOTUNE)

# ===========================
# 2.5) Human-readable class names
# ===========================
SIGNNAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for >3.5t", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", ">3.5t prohibited",
    "No entry", "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all limits", "Turn right ahead", "Turn left ahead", "Ahead only",
    "Go straight or right", "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing", "End no passing >3.5t"
]
id_to_label = {i: SIGNNAMES[i] for i in range(NUM_CLASSES)}

# ===========================
# 3) Data Augmentation (realistic; no flips)
# ===========================
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08, fill_mode="nearest"),
    tf.keras.layers.RandomZoom(0.12, fill_mode="nearest"),
    tf.keras.layers.RandomContrast(0.15),
    tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
    tf.keras.layers.GaussianNoise(0.01),
], name="augment")

# ===========================
# 4) Model (EfficientNetB0 TL)
# ===========================
base = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.layers.Rescaling(1./255)(inputs)
x = data_augmentation(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.35)(x)
outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs, name="EffNetB0_GTSRB")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ===========================
# 5) Train (stage 1: frozen base)
# ===========================
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_ROOT / "gtsrb_best.keras"),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=6,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]

epochs_stage1 = 20
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs_stage1,
    callbacks=callbacks,
    class_weight=class_weights
)

# ===========================
# 6) Fine-tune (unfreeze top blocks)
# ===========================
unfreeze = 60
for layer in base.layers[-unfreeze:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

epochs_stage2 = 20
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs_stage2,
    callbacks=callbacks,
    class_weight=class_weights
)

best_model_path = MODEL_ROOT / "gtsrb_best.keras"
if best_model_path.exists():
    best_model = tf.keras.models.load_model(best_model_path)
else:
    print("Best model not found on disk; using latest weights.")
    best_model = model

if DRIVE_PROJECT and best_model_path.exists():
    best_model_drive_path = DRIVE_PROJECT / "gtsrb_best.keras"
    shutil.copy(str(best_model_path), str(best_model_drive_path))
    print("Saved best model to Drive:", best_model_drive_path)

# ===========================
# 7) Evaluation (Val + Official Test)
# ===========================
def eval_dataset(ds, name="dataset"):
    y_true, y_pred = [], []
    for images, labels in ds:
        probs = best_model.predict(images, verbose=0)
        pred = np.argmax(probs, axis=1)
        true = np.argmax(labels.numpy(), axis=1)
        y_true.extend(true.tolist())
        y_pred.extend(pred.tolist())
    print(f"\n=== {name.upper()} RESULTS ===")
    print(classification_report(y_true, y_pred, digits=4,
                                target_names=[id_to_label[i] for i in range(NUM_CLASSES)]))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix shape:", cm.shape)
    return y_true, y_pred

_ = eval_dataset(val_ds, name="validation")
_ = eval_dataset(test_ds, name="official test")

# ===========================
# 8) Gradio Demo (Upload + Webcam)
# ===========================
def predict_image(img):
    if img is None:
        return {"Prediction": None}, None
    img_tensor = tf.convert_to_tensor(img)
    img_tensor = tf.image.resize(img_tensor, (IMG_SIZE, IMG_SIZE))
    img_tensor = tf.expand_dims(img_tensor, axis=0)
    probs = best_model.predict(img_tensor, verbose=0)[0]
    topk_idx = np.argsort(probs)[::-1][:3]
    topk = {id_to_label[i]: float(probs[i]) for i in topk_idx}
    label_text = f"Top-1: {id_to_label[topk_idx[0]]} ({probs[topk_idx[0]]:.2%})"
    return topk, label_text

with gr.Blocks(title="GTSRB Traffic Sign Classifier") as demo:
    gr.Markdown("# 🚦 Traffic Sign Classifier\nUpload an image or use your webcam.")
    image = gr.Image(sources=["upload", "webcam"], type="numpy", label="Input image")
    out_score = gr.Label(num_top_classes=3, label="Top-3 predictions (names)")
    out_text = gr.Textbox(label="Summary", interactive=False)
    btn = gr.Button("Predict")
    btn.click(fn=predict_image, inputs=image, outputs=[out_score, out_text])

print("Launching Gradio demo...")
demo.launch(share=True)

# ===========================
# 9) (Optional) Export to TF Lite / TF.js
# ===========================
# To export the model, you can uncomment and run the following lines.
#
# # TF Lite Conversion:
# print("Converting to TensorFlow Lite...")
# converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
# tflite_model = converter.convert()
# with open(MODEL_ROOT / "gtsrb_best.tflite", "wb") as f:
#     f.write(tflite_model)
# print("TFLite model saved.")

# # TF.js Conversion:
# # First, install tensorflowjs: pip install tensorflowjs
# print("Converting to TensorFlow.js...")
# os.system(f"tensorflowjs_converter --input_format=keras {best_model_path} {MODEL_ROOT}/tfjs_model")
# print("TF.js model saved.")
