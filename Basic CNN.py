import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ---------- PATHS ----------
DATASET_PATH = r"E:\week7dataset"
MODEL_PATH = "fruit_cnn_model_tf215.keras"

# ---------- PARAMETERS ----------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ---------- DATA GENERATOR ----------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

num_classes = train_data.num_classes

# ---------- CNN MODEL ----------
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------- TRAIN ----------
print("\n🚀 Training Basic CNN model...\n")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# ---------- ACCURACY GRAPH ----------
plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Basic CNN - Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training Accuracy", "Validation Accuracy"])
plt.show()

# ---------- SAVE MODEL ----------
model.save(MODEL_PATH)

# ---------- COMPARISON INFO ----------
print("\n📊 Basic CNN Summary")
print("Architecture Type: Basic CNN")
print("Epochs:", EPOCHS)
print("Total Parameters:", model.count_params())
print("Final Training Accuracy:", history.history["accuracy"][-1])
print("Final Validation Accuracy:", history.history["val_accuracy"][-1])
print("Class mapping:", train_data.class_indices)