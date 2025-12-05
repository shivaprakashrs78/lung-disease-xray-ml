# train.py  (improved accuracy version)

import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG19
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ------------------------
# CONFIG
# ------------------------
DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

EPOCHS_STAGE1 = 5   # freeze base model, train top
EPOCHS_STAGE2 = 5   # fine-tune last block (can change to 3 if you want faster)

# ------------------------
# DATA GENERATORS
# ------------------------
train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")
test_dir = os.path.join(DATA_DIR, "test")

# Stronger augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest",
)

val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

val_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
)

test_generator = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

print("\nClass indices (folder -> label index):")
print(train_generator.class_indices)

# Save class indices for prediction script
with open("class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f, indent=4)

# ------------------------
# BUILD MODEL (VGG19)
# ------------------------
base_model = VGG19(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
)

# ------ Top layers ------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
outputs = Dense(4, activation="softmax")(x)  # 4 classes

model = Model(inputs=base_model.input, outputs=outputs)

# ------------------------
# STAGE 1: TRAIN TOP LAYERS ONLY
# ------------------------
for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

checkpoint = ModelCheckpoint(
    "vgg19_lung_disease_finetuned.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)

early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    verbose=1,
)

print("\n===== STAGE 1: Training top layers (frozen VGG19) =====\n")

history_stage1 = model.fit(
    train_generator,
    epochs=EPOCHS_STAGE1,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stop, reduce_lr],
)

# ------------------------
# STAGE 2: FINE-TUNE LAST BLOCK OF VGG19
# ------------------------

print("\n===== STAGE 2: Fine-tuning last VGG19 block (block5_*) =====\n")

# Unfreeze only block5_* layers
for layer in base_model.layers:
    layer.trainable = False
for layer in base_model.layers:
    if "block5" in layer.name:
        layer.trainable = True

# Re-compile with a smaller learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# Optional: reset callbacks (EarlyStopping fresh for fine-tuning)
early_stop_ft = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr_ft = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    verbose=1,
)

history_stage2 = model.fit(
    train_generator,
    epochs=EPOCHS_STAGE2,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stop_ft, reduce_lr_ft],
)

# ------------------------
# TEST EVALUATION
# ------------------------
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")
