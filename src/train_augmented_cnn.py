import argparse
import os

import mat73
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.metrics import AUC
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2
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


def create_augmented_model(
    input_shape: tuple[int, int, int] = (128, 128, 1), num_classes: int = 3
) -> Model:
    inputs = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2(0.01))(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(64, (3, 3), padding="same", kernel_regularizer=l2(0.01))(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy", AUC(name="auc")],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train regularized CNN with data augmentation on Figshare MRI dataset."
    )
    parser.add_argument(
        "--data-dir", required=True, help="Path to directory containing .mat files."
    )
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--weights-path",
        type=str,
        default="best_model.weights.h5",
        help="Path to save best weights.",
    )
    args = parser.parse_args()

    x_data, y_data = load_dataset(args.data_dir)
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=args.test_size,
        random_state=args.seed,
    )

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    model = create_augmented_model(
        input_shape=x_train.shape[1:], num_classes=y_data.shape[1]
    )
    checkpoint = ModelCheckpoint(
        args.weights_path,
        verbose=1,
        save_best_only=True,
        save_weights_only=True,
    )
    early_stopping = EarlyStopping(patience=10, verbose=1)

    model.fit(
        datagen.flow(x_train, y_train, batch_size=args.batch_size),
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        callbacks=[checkpoint, early_stopping],
    )

    if os.path.exists(args.weights_path):
        model.load_weights(args.weights_path)

    loss, accuracy, auc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f} / Test Accuracy: {accuracy:.4f} / Test AUC: {auc:.4f}")


if __name__ == "__main__":
    main()