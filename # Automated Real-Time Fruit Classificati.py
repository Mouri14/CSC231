# Automated Real-Time Fruit Classification System
# Import necessary libraries
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --------------------------
# Step 1: Data Preprocessing
# --------------------------
train_dir = 'project/train'
test_dir = 'project/test'

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(
    train_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical'
)

test_set = test_datagen.flow_from_directory(
    test_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical'
)

# --------------------------
# Step 2: Build CNN Model
# --------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(train_set.num_classes, activation='softmax')
])

# --------------------------
# Step 3: Compile the Model
# --------------------------
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --------------------------
# Step 4: Train the Model
# --------------------------
model.fit(train_set, epochs=10, validation_data=test_set)

# --------------------------
# Step 5: Test a Single Image
# --------------------------
from tensorflow.keras.preprocessing import image

test_image = image.load_img('project/test/apple/1_100.jpg', target_size=(64, 64))
test_image = image.img_to_array(test_image)
test_image = np.expand_dims(test_image, axis=0)
result = model.predict(test_image)

print("Prediction result:", result)
print("Class indices:", train_set.class_indices)

# --------------------------
# Step 6: Real-Time Prediction (Webcam)
# --------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    fruit_class = list(train_set.class_indices.keys())[np.argmax(prediction)]

    cv2.putText(frame, fruit_class, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow('Fruit Classification', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
