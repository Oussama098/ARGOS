from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT_DIR / "src"))
from services.translation_service import TranslationService

translator = TranslationService()

text = "导论与三家分晋"

result = translator.translate_bilingual(text)

print("Original :", result["original"])
print("Français :", result["fr"])
print("English  :", result["en"])