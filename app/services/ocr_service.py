# from fastapi import UploadFile
# from PIL import Image, ImageOps
# from pillow_heif import register_heif_opener
# import pytesseract
# import io
# import json

# from app.schemas import ReceiptData
# from app.services.ollama_service import OllamaService

# register_heif_opener()


# class OCRService:

#     def __init__(self):
#         self.ollama = OllamaService()

#     async def extract_text(self, file: UploadFile):

#         try:
#             # Read image
#             image_bytes = await file.read()

#             # Open image
#             image = Image.open(io.BytesIO(image_bytes))

#             # Fix phone photo orientation
#             image = ImageOps.exif_transpose(image)

#             # Convert to RGB
#             image = image.convert("RGB")

#             # OCR
#             text = pytesseract.image_to_string(
#                 image,
#                 lang="khm"
#             )

#             print("\n========== OCR TEXT ==========")
#             print(text)
#             print("==============================")

#             # Send OCR text to Ollama
#             result = await self.ollama.extract_receipt(text)

#             print("\n========== RAW OLLAMA RESPONSE ==========")
#             print(repr(result))
#             print("=========================================")

#             # Remove markdown if present
#             result = result.strip()
#             result = result.replace("```json", "")
#             result = result.replace("```", "")
#             result = result.strip()

#             print("\n========== CLEANED JSON ==========")
#             print(result)
#             print("==================================")

#             # Parse JSON
#             data = json.loads(result)

#             # ---------------- NEW ----------------
#             # Convert empty strings to None
#             for key, value in data.items():
#                 if value == "":
#                     data[key] = None

#             # If total is still a string, convert it
#             if data.get("total") is not None:
#                 try:
#                     data["total"] = float(data["total"])
#                 except (ValueError, TypeError):
#                     data["total"] = None
#             # -------------------------------------

#             print("\n========== PARSED DATA ==========")
#             print(data)
#             print(type(data))
#             print("=================================")

#             # Convert to Pydantic model
#             receipt = ReceiptData(**data)

#             print("\n========== RECEIPT MODEL ==========")
#             print(receipt)
#             print("===================================")

#             return receipt

#         except json.JSONDecodeError as e:
#             print("\nJSON Decode Error")
#             print(e)
#             print("Raw Ollama Response:")
#             print(result if 'result' in locals() else "No response")

#             raise Exception(
#                 "Ollama returned invalid JSON."
#             )

#         except Exception as e:
#             print("\nOCR SERVICE ERROR")
#             print(e)
#             raise