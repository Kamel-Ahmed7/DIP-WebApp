import os
import sys

# إضافة جذر المشروع لمسار بايثون عشان يلاقي algorithms و app
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app
