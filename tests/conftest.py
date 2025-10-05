# tests/conftest.py
import os
import sys

# Put project root (one level up from tests/) on sys.path so tests can import src.*
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
