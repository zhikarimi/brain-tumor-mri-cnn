import argparse
import os

import mat73
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


def list_mat_files(directory: str) -> list[str]:
    return sorted(
        os.path.join(directory, file)
        for file in os.listdir(directory)
        if file.endswith(".mat")
    )


def load_data_from_mat_file(file_path: str) -> tuple[np.ndarray, int]:
    data = mat73.loadmat(file_path)
    image = np.array(data["cjdata"]["image"], dtype=np.float32)
    label = int(data["cjdata"]["label"]) - 1
    return image, label


def load_dataset(
    data_directory: str, image_size: tuple[int, int] = (128, 128)
) -> tuple[np.ndarray, np.ndarray]:
    mat_files = list_mat_files(data_directory)
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in: {data_directory}")

    images: list[np.ndarray] = []
    labels: list[int] = []

    for file_path in mat_files:
        image, label = load_data_from_mat_file(file_path)
        resized = np.array(Image.fromarray(image).resize(image_size), dtype=np.float32)
        images.append(resized)
        labels.append(label)

    x_data = np.array(images, dtype=np.float32) / 255.0
    x_data = x_data[..., np.newaxis]
    y_data = to_categorical(np.array(labels, dtype=np.int32), num_classes=3)
    return x_data, y_data


def build_cnn_model(
    input_shape: tuple[int, int, int] = (128, 128, 1), num_classes: int = 3
) -> Sequential:
    model = Sequential(
        [
            Conv2D(32, kernel_size=3, activation="relu", input_shape=input_shape),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(64, kernel_size=3, activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy", "Precision", "Recall"],
    )
    return model


def plot_training_history(history, output_path: str | None = None) -> None:
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Test")
    plt.title("Model Accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")
    plt.legend(loc="upper left")

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Test")
    plt.title("Model Loss")
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend(loc="upper left")

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CNN on Figshare Brain Tumor MRI dataset."
    )
    parser.add_argument(
        "--data-dir", required=True, help="Path to directory containing .mat files."
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for train/test split."
    )
    parser.add_argument(
        "--save-plot", type=str, default=None, help="Optional path to save training plot."
    )
    args = parser.parse_args()

    x_data, y_data = load_dataset(args.data_dir)
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=args.test_size,
        random_state=args.seed,
    )

    model = build_cnn_model(
        input_shape=x_train.shape[1:], num_classes=y_data.shape[1]
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    plot_training_history(history, output_path=args.save_plot)
    scores = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {scores[0]:.4f}")
    print(f"Test Accuracy: {scores[1]:.4f}")
    print(f"Test Precision: {scores[2]:.4f}")
    print(f"Test Recall: {scores[3]:.4f}")


if __name__ == "__main__":
    main()