"""
Automatic Cough Recognition Pipeline
TIPE - Lycée Janson-de-Sailly, 2021-2022

Binary audio classification: cough (1) vs. environmental sound (0)
Pipeline: WebM/WAV → Mel Spectrogram (Librosa) → CNN (Keras)
Achieved: ~91% validation accuracy
"""

import argparse
import glob
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")

# ─── PATHS ────────────────────────────────────────────────────────────────────

BASE = Path(__file__).resolve().parents[1]


def find_existing_path(*candidates):
    for candidate in candidates:
        path = BASE / candidate
        if path.exists():
            return path
    return BASE / candidates[0]


COUGH_DIR = find_existing_path(
    Path("TEST") / "public_dataset" / "public_dataset",
    Path("public_dataset") / "public_dataset",
)
US8K_ROOT = find_existing_path(
    Path("UrbanSound8K.tar") / "UrbanSound8K" / "UrbanSound8K",
    Path("TEST") / "UrbanSound8K.tar" / "UrbanSound8K" / "UrbanSound8K",
)
US8K_AUDIO = US8K_ROOT / "audio"
US8K_CSV = US8K_ROOT / "metadata" / "UrbanSound8K.csv"
OUTPUT_DIR = BASE / "outputs"

# ─── HYPERPARAMETERS ──────────────────────────────────────────────────────────

SAMPLE_RATE  = 22050        # Hz
DURATION     = 4.0          # seconds – clips padded / truncated to this length
N_MELS       = 128          # mel frequency bins
N_FFT        = 2048
HOP_LENGTH   = 512
TARGET_SHAPE = (128, 173)   # (n_mels, time_frames) for 4 s at 22050 Hz / 512 hop

BATCH_SIZE   = 32
EPOCHS       = 30
VAL_SPLIT    = 0.2
RANDOM_STATE = 42


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalise_shape(feature):
    n_rows, n_cols = TARGET_SHAPE
    rows, cols = feature.shape
    if rows < n_rows:
        feature = np.pad(feature, ((0, n_rows - rows), (0, 0)))
    else:
        feature = feature[:n_rows, :]
    if cols < n_cols:
        feature = np.pad(feature, ((0, 0), (0, n_cols - cols)))
    else:
        feature = feature[:, :n_cols]
    return feature

# ─── FEATURE EXTRACTION ───────────────────────────────────────────────────────

def extract_mel_spectrogram(file_path, sr=SAMPLE_RATE, duration=DURATION,
                             n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Load an audio file (WAV or WebM) and return a normalised log-mel spectrogram
    of shape (n_mels, time_frames).

    Clips are padded with zeros or truncated to `duration` seconds so that every
    sample has the same shape regardless of the original recording length.
    """
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
    except Exception as e:
        print(f"  [WARN] Could not load {os.path.basename(file_path)}: {e}")
        return None

    # Pad to fixed length if the clip is shorter than `duration`
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    # Mel spectrogram → dB scale
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                        n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)

    # Normalise to [0, 1]
    S_min, S_max = S_db.min(), S_db.max()
    if S_max - S_min > 0:
        S_db = (S_db - S_min) / (S_max - S_min)

    return S_db


# ─── DATASET LOADING ──────────────────────────────────────────────────────────

def load_cough_samples(cough_dir, max_samples=None):
    """
    Load cough samples from the Virufy public dataset.
    Each recording is a .webm file.  The accompanying .json contains metadata.
    Returns (features, labels) arrays.
    """
    print("Loading cough samples…")
    webm_files = sorted(glob.glob(os.path.join(str(cough_dir), "*.webm")))
    if max_samples:
        webm_files = webm_files[:max_samples]

    features, labels = [], []
    for i, fp in enumerate(webm_files):
        if i % 500 == 0:
            print(f"  {i}/{len(webm_files)}")
        mel = extract_mel_spectrogram(fp)
        if mel is not None:
            features.append(mel)
            labels.append(1)  # cough = positive class

    print(f"  Loaded {len(features)} cough samples.")
    return features, labels


def load_urbansound_samples(us8k_audio, us8k_csv, max_samples=None):
    """
    Load all UrbanSound8K clips (non-cough = negative class).
    Audio files live in fold1/ … fold10/ subdirectories.
    Returns (features, labels) arrays.
    """
    print("Loading UrbanSound8K samples…")
    meta = pd.read_csv(us8k_csv)
    if max_samples:
        meta = meta.sample(n=max_samples, random_state=RANDOM_STATE)

    features, labels = [], []
    for i, row in enumerate(meta.itertuples()):
        if i % 500 == 0:
            print(f"  {i}/{len(meta)}")
        fp = Path(us8k_audio) / f"fold{row.fold}" / row.slice_file_name
        if not fp.exists():
            continue
        mel = extract_mel_spectrogram(str(fp))
        if mel is not None:
            features.append(mel)
            labels.append(0)  # non-cough = negative class

    print(f"  Loaded {len(features)} non-cough samples.")
    return features, labels


def build_dataset(max_cough=None, max_noncough=None):
    """
    Combine cough and non-cough samples into a balanced dataset.
    Returns X (N, n_mels, time_frames, 1) and y (N,).
    """
    cough_feat, cough_lab     = load_cough_samples(COUGH_DIR, max_samples=max_cough)
    noncough_feat, noncough_lab = load_urbansound_samples(US8K_AUDIO, US8K_CSV,
                                                           max_samples=max_noncough)

    all_features = cough_feat + noncough_feat
    all_labels   = cough_lab  + noncough_lab

    resized = [normalise_shape(feat) for feat in all_features]

    X = np.array(resized)[..., np.newaxis]   # add channel dim → (N, 128, 173, 1)
    y = np.array(all_labels, dtype=np.float32)

    print(f"\nDataset: {X.shape[0]} samples  |  "
          f"cough={int(y.sum())}  non-cough={int((1-y).sum())}")
    return X, y


# ─── MODEL ────────────────────────────────────────────────────────────────────

def build_model(input_shape=(*TARGET_SHAPE, 1)):
    """
    Small CNN for binary spectrogram classification.
    Input: (n_mels, time_frames, 1)  →  Output: sigmoid probability of cough.
    """
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier head
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),   # binary output
    ], name="CoughCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─── TRAINING ─────────────────────────────────────────────────────────────────

def train(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=VAL_SPLIT, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)}  |  Val: {len(X_val)}")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=3, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(str(OUTPUT_DIR / "best_cough_model.keras"),
                                        monitor="val_accuracy",
                                        save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    return model, history, X_val, y_val


# ─── EVALUATION ───────────────────────────────────────────────────────────────

def plot_history(history):
    ensure_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],     label="Train accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train loss")
    axes[1].plot(history.history["val_loss"], label="Val loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_history.png", dpi=100)
    plt.show()


def evaluate(model, X_val, y_val):
    ensure_output_dir()
    y_pred_prob = model.predict(X_val).ravel()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nValidation accuracy: {val_acc*100:.1f}%  |  Loss: {val_loss:.4f}")
    print("\nClassification report:")
    print(classification_report(y_val, y_pred, target_names=["Non-cough", "Cough"]))

    cm = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Non-cough", "Cough"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Non-cough", "Cough"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=100)
    plt.show()


# ─── VISUALISE A SAMPLE ───────────────────────────────────────────────────────

def visualise_samples():
    """
    Plot a waveform + mel spectrogram for one cough and one urban sound sample.
    Reproduces the type of figure shown on LinkedIn.
    """
    ensure_output_dir()
    cough_files = sorted(glob.glob(os.path.join(str(COUGH_DIR), "*.webm")))
    us8k_meta   = pd.read_csv(US8K_CSV)
    first_row   = us8k_meta.iloc[0]
    env_file    = os.path.join(US8K_AUDIO,
                               f"fold{first_row['fold']}",
                               first_row["slice_file_name"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))

    for col, (fp, label) in enumerate([(cough_files[0], "Cough"),
                                        (env_file, f"Urban: {first_row['class']}")]):
        try:
            y, sr = librosa.load(fp, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        except Exception:
            continue

        # Waveform
        librosa.display.waveshow(y, sr=sr, ax=axes[0, col])
        axes[0, col].set_title(f"{label} – Waveform")
        axes[0, col].set_xlabel("Time (s)")

        # Mel spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                            n_fft=N_FFT, hop_length=HOP_LENGTH)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=sr, hop_length=HOP_LENGTH,
                                        x_axis="time", y_axis="mel",
                                        ax=axes[1, col])
        axes[1, col].set_title(f"{label} – Mel Spectrogram")
        fig.colorbar(img, ax=axes[1, col], format="%+2.0f dB")

    plt.suptitle("Waveform & Mel Spectrogram comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "waveform_mel_comparison.png", dpi=100)
    plt.show()


# ─── INFERENCE ────────────────────────────────────────────────────────────────

def predict_file(model, file_path):
    """
    Predict whether a single audio file contains a cough.
    Returns probability and label.
    """
    mel = extract_mel_spectrogram(file_path)
    if mel is None:
        print("Could not load file.")
        return

    mel = normalise_shape(mel)

    x = mel[np.newaxis, ..., np.newaxis]   # (1, 128, 173, 1)
    prob = model.predict(x, verbose=0)[0, 0]
    label = "COUGH" if prob >= 0.5 else "NON-COUGH"
    print(f"Prediction: {label}  (confidence: {prob*100:.1f}%)")
    return prob, label


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train or run the cough recognition model.")
    parser.add_argument("--mode", choices=["train", "visualize", "predict"], default="train")
    parser.add_argument("--max-cough", type=int, default=3000)
    parser.add_argument("--max-noncough", type=int, default=3000)
    parser.add_argument("--predict-file", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "visualize":
        visualise_samples()
    elif args.mode == "predict":
        model_path = OUTPUT_DIR / "best_cough_model.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not args.predict_file:
            raise ValueError("--predict-file is required in predict mode")
        model = keras.models.load_model(model_path)
        predict_file(model, args.predict_file)
    else:
        X, y = build_dataset(max_cough=args.max_cough, max_noncough=args.max_noncough)
        model, history, X_val, y_val = train(X, y)
        plot_history(history)
        evaluate(model, X_val, y_val)

        test_wav = BASE / "TEST" / "toux.wav"
        if test_wav.exists():
            print(f"\nTesting on: {test_wav}")
            predict_file(model, str(test_wav))
