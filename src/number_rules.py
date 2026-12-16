

def is_number_part(text: str, allow_decimal: bool = True) -> bool:
    """Check if text is the start of av valid JSON number.

    Only numbers without an exponent are allowed, like '-3' or '2.5.

    Args:
        text: The text generated so far.

    Returns:
        True if more characters couls still turn into a valid number.
    """
    text = text.removeprefix("-")
    if not text:
        return True
    if text.startswith("."):
        return False
    if text.startswith("0") and len(text) >= 2 and text[1].isdigit():
        return False
    point = False
    for char in text:
        if point and char == ".":
            return False
        if char == "." and not allow_decimal:
            return False
        if char == ".":
            point = True
        if not char.isdigit() and char != ".":
            return False
    return True


def is_complete_number(text: str, allow_decimal: bool = True) -> bool:
    """check if text is a complete, valid JSON number.

    Args:
        text: The text to check.

    Returns:
        True if the text is a valid number that may end here.
    """
    if not is_number_part(text, allow_decimal):
        return False
    text = text.removeprefix("-")
    if not text or text.endswith("."):
        return False
    return True
