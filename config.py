# config.py
import os
from dotenv import load_dotenv

load_dotenv()  # carga .env

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("No se encontró OPENAI_API_KEY en el .env")