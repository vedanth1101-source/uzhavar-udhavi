"""Detect and mask personal data in Kisan Call Centre answers.

Rules (from the challenge: "No personal, confidential or unsafe content"):
- Any run of 10 or more digits (mobile numbers, landlines with STD code,
  Aadhaar-like and bank account numbers) is masked, except public toll-free
  numbers starting with 1800 or the 155xxx government helpline range.
- Email addresses are masked.
- Rows whose answer contains an Indian mobile number are dropped by the seed
  builder, because those answers usually name an individual official.
"""
import re

PHONE_MASK = "[PHONE]"
EMAIL_MASK = "[EMAIL]"
MIN_PHONE_DIGITS = 10

_DIGIT_RUN = re.compile(r"\+?\d[\d \-–]{6,}\d")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_MOBILE = re.compile(r"(?<!\d)(?:\+?91[ \-]?)?[6-9]\d{4}[ \-]?\d{5}(?!\d)")
_PUBLIC_PREFIXES = ("1800", "155")


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_public_number(digits: str) -> bool:
    return digits.startswith(_PUBLIC_PREFIXES)


def _mask_run(match: re.Match[str]) -> str:
    run = match.group(0)
    digits = _digits(run)
    if len(digits) < MIN_PHONE_DIGITS or _is_public_number(digits):
        return run
    return PHONE_MASK


def has_mobile(text: str) -> bool:
    """True if the text contains an Indian mobile number."""
    return bool(_MOBILE.search(text))


def scrub(text: str) -> str:
    """Mask phone-like digit runs and emails; leave dates, amounts and PIN codes."""
    masked = _EMAIL.sub(EMAIL_MASK, text)
    return _DIGIT_RUN.sub(_mask_run, masked)


def contains_pii(text: str) -> bool:
    """True if the text still contains a maskable number or an email address."""
    return scrub(text) != text
