import tensorflow as tf
import numpy as np
import cv2
from PIL import ImageFont, ImageDraw, Image

# Tamil vowel labels in order
LABELS = ['அ','ஆ','இ','ஈ','உ','ஊ','எ','ஏ','ஐ','ஒ','ஓ','ஔ']

model = tf.keras.models.load_model('tamil_vowel_model.h5')

# Drawing window setup
canvas = np.zeros((400, 400), dtype=np.uint8)
drawing = False

def predict_character():
    img = cv2.resize(canvas, (64, 64))
    img = img.reshape(1, 64, 64, 1) / 255.0
    pred = model.predict(img, verbose=0)
    idx = np.argmax(pred)
    confidence = pred[0][idx] * 100
    return LABELS[idx], confidence

def draw_tamil_text(img_gray, text, position):
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/latha.ttf", 40)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=(255, 255, 255))
    result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2GRAY)
    return result

def draw(event, x, y, flags, param):
    global drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(canvas, (x, y), 10, 255, -1)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        char, conf = predict_character()
        print(f"Predicted: {char} ({conf:.1f}% confidence)")

cv2.namedWindow('Draw Tamil Vowel')
cv2.setMouseCallback('Draw Tamil Vowel', draw)

print("Draw a Tamil vowel | Press 'c' to clear | Press 'q' to quit")

while True:
    display = canvas.copy()
    char, conf = predict_character()
    display = draw_tamil_text(display, f'{char}  {conf:.1f}%', (10, 350))
    cv2.imshow('Draw Tamil Vowel', display)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0

cv2.destroyAllWindows()