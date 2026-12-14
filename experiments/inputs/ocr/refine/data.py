"""Normalization for OCR alignment."""

import re, unicodedata


def clean(s):
    return re.sub(r"[^0-9A-Z一-鿿]", "", "".join(unicodedata.normalize("NFKC", s).upper().split()))
