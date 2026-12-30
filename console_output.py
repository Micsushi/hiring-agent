"""Write CLI text using the active output stream's encoding."""

import sys


def console_print(message: str = "") -> None:
    """Escape only characters that the destination cannot encode."""
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding:
        message = message.encode(encoding, errors="backslashreplace").decode(encoding)
    print(message)
