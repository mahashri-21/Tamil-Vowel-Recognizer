import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# Fix your username here
TRAIN_DIR = r"C:\Users\mxhxs\Downloads\archive\80-20-split\train-test-classwise\train"
TEST_DIR  = r"C:\Users\mxhxs\Downloads\archive\80-20-split\train-test-classwise\test"

# Only vowel folders 001 to 012
VOWEL_FOLDERS = [f"{i:03d}" for i in range(1, 13)]
print("Targeting folders:", VOWEL_FOLDERS)

IMG_SIZE = (64, 64)
BATCH_SIZE = 32

# Data loading with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='categorical',
    classes=VOWEL_FOLDERS  # Only load folders 001-012
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='categorical',
    classes=VOWEL_FOLDERS
)

print("Classes found:", train_data.num_classes)
print("Training samples:", train_data.samples)
print("Testing samples:", test_data.samples)

# Build the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 1)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(12, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model
history = model.fit(
    train_data,
    epochs=20,
    validation_data=test_data
)

# Save the model
model.save('tamil_vowel_model.h5')
print("Model saved!")

# Plot accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Tamil Vowel Recognizer - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_plot.png')
plt.show()
print("Done!")