# 1. IMPORT LIBRARIES

import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# 2. BASIC CONFIG

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_STAGE_1 = 10
EPOCHS_STAGE_2 = 20


# 3. DATA GENERATOR (FUNCTION)

def create_datagen():
    return ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=30,
        zoom_range=0.25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=[0.8, 1.2],
        horizontal_flip=True,
        fill_mode="nearest"
    )


# 4. STAGE 1 DATA (FRESH GENERATOR)

datagen_1 = create_datagen()

train_data_1 = datagen_1.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data_1 = datagen_1.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

NUM_CLASSES = train_data_1.num_classes
print("Classes detected:", NUM_CLASSES)
print(" Class labels:", train_data_1.class_indices)


# 5. BUILD MODEL (MOBILENETV2)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze base model for Stage 1
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# 6. CALLBACKS

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        min_lr=1e-6
    )
]


# 7. TRAINING – STAGE 1

print("\n STAGE 1: Training classifier head\n")

model.fit(
    train_data_1,
    validation_data=val_data_1,
    epochs=EPOCHS_STAGE_1,
    callbacks=callbacks
)


# 8. STAGE 2 DATA (NEW GENERATOR)

datagen_2 = create_datagen()

train_data_2 = datagen_2.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data_2 = datagen_2.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)


# 9. FINE-TUNING – STAGE 2

print("\n STAGE 2: Fine-tuning top MobileNetV2 layers\n")

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data_2,
    validation_data=val_data_2,
    epochs=EPOCHS_STAGE_2,
    callbacks=callbacks
)


# 10. SAVE FINAL MODEL

model.save("model/skin_disease_model.h5")
print("\nFINAL MODEL SAVED SUCCESSFULLY")
