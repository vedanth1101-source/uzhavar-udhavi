import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pii import PHONE_MASK, EMAIL_MASK, contains_pii, has_mobile, scrub  # noqa: E402


@pytest.mark.parametrize(
    "number",
    [
        "044-28583323",
        "044 2858 3323",
        "04428583323",
        "0452 – 2422956",
        "0451 24 32 293",
        "04146 227788",
        "9442522869",
        "+91 94425 22869",
        "1234 5678 9012",  # Aadhaar-like
    ],
)
def test_masks_phone_and_id_numbers(number: str) -> None:
    text = f"தொடர்பு எண்: {number} அணுகவும்"
    assert scrub(text) == f"தொடர்பு எண்: {PHONE_MASK} அணுகவும்"


@pytest.mark.parametrize(
    "text",
    [
        "கடைசி தேதி : 18-01-2021",  # date
        "தாராபுரம் - 638 656.",  # PIN code
        "தொகை ரூ . 247.73",  # amount
        "ஆண்டுக்கு ரூ.6000 மூன்று தவணைகளில்",  # amount
        "Kisan Call Centre 1800-180-1551",  # public toll-free
        "PM-KISAN helpline 155261",  # 155xxx helpline
    ],
)
def test_keeps_dates_amounts_pincodes_and_public_helplines(text: str) -> None:
    assert scrub(text) == text
    assert not contains_pii(text)


def test_masks_email() -> None:
    assert scrub("mail: pmkisan-ict@gov.in") == f"mail: {EMAIL_MASK}"


def test_scrubbed_text_has_no_pii_left() -> None:
    text = "சரவணன் - 9442522869, அலுவலகம் 044 2858 3323"
    assert contains_pii(text)
    assert not contains_pii(scrub(text))


def test_has_mobile_detects_mobiles_only() -> None:
    assert has_mobile("சரவணன் - 9442522869.")
    assert has_mobile("+91 94425 22869")
    assert not has_mobile("044-28583323")
    assert not has_mobile("1800-180-1551")
