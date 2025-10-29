import cv2
import pytesseract
import numpy as np
import pyttsx3
from pytesseract import Output
from googletrans import Translator

pytesseract.pytesseract.tesseract_cmd = r"\Tesseract-OCR\tesseract.exe"

def get_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def thresholding(image):
    return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def remove_noise(image):
    return cv2.medianBlur(image, 3)

def deskew(image):
    coords = np.column_stack(np.where(image > 0))
    if coords.shape[0] == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

translator = Translator()
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 0.9)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = get_grayscale(frame)
    thresh = thresholding(gray)
    noise_removed = remove_noise(thresh)
    processed_image = deskew(noise_removed)

    detected_text = pytesseract.image_to_string(processed_image, lang="eng+deu+fra+spa+hin+tam")

    if detected_text.strip():
        translated_text = translator.translate(detected_text, dest='en').text
        engine.say(translated_text)
        engine.runAndWait()

    cv2.imshow('OCR Output', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
