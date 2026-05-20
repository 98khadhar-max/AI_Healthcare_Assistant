import pytesseract
from PIL import Image

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load image
img = Image.open("sample_report.png.jpeg")

# Extract text
text = pytesseract.image_to_string(img)

print("===== EXTRACTED REPORT TEXT =====")
print(text)

print("\n===== HEALTH ANALYSIS =====")

# Convert to lowercase
lower_text = text.lower()

# Simple health analysis
if "haemoglobin 15" in lower_text or "hemoglobin 15" in lower_text:
    print("Hemoglobin is normal.")

if "platelet count 300000" in lower_text:
    print("Platelet count is normal.")

if "wbc" in lower_text or "leucocyte" in lower_text:
    print("White blood cells detected.")

print("\nAI Health Report Completed.")