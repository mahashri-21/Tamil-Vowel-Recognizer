# Tamil Vowel Recognizer 🔤

A Convolutional Neural Network (CNN) that recognizes all 12 Tamil vowels (உயிர் எழுத்து) in real time using a live drawing window.

## Results
- **Validation Accuracy: 97%**
- Training samples: 5520
- Test samples: 1451
- Classes: 12 Tamil vowels

## Demo
![Accuracy Plot](accuracy_plot.png)

> Real-time prediction — draw a Tamil vowel using your mouse and the model predicts instantly.

## Tamil Vowels Recognized
அ ஆ இ ஈ உ ஊ எ ஏ ஐ ஒ ஓ ஔ

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pillow

## Model Architecture
- 3 Convolutional layers with ReLU activation
- MaxPooling after each Conv layer
- Dense layer with 256 neurons
- Dropout (0.5) to prevent overfitting
- Softmax output for 12 classes

## How to Run

**Train the model:**
```bash
python tamil_recognizer.py
```

**Run real time prediction:**
```bash
python predict.py
```
Draw a Tamil vowel on the canvas using your mouse. Press `C` to clear, `Q` to quit.

## Dataset
- Source: uTHCD dataset via Kaggle
- 80-20 train-test split
- Grayscale images resized to 64x64

## Future Plans
- Collect real handwritten samples via survey
- Extend to full Tamil alphabet (247 characters)
- Deploy on edge device using TensorFlow Lite

## Author
Mahashri — EEE Student, ACGCET Karaikudi
Interested in Edge AI and embedded machine learning systems.
