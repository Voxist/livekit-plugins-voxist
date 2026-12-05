"""Data models and enums for Voxist STT plugin."""

from __future__ import annotations

import re

# SEC-002 FIX: Regex pattern for language code validation
# Matches formats like: fr, en, de, fr-FR, en-US, fr-medical
# Pattern: 2 lowercase letters, optionally followed by hyphen and 2+ lowercase letters
# Using \Z instead of $ to ensure no trailing newlines are accepted
LANGUAGE_FORMAT_PATTERN = re.compile(r'^[a-z]{2}(-[a-zA-Z]{2,8})?\Z')


def validate_language_format(language: str) -> bool:
    """
    Validate language code format using regex.

    SEC-002 FIX: Defense-in-depth validation beyond allowlist check.
    Prevents potential injection if SUPPORTED_LANGUAGES is modified incorrectly.

    Args:
        language: Language code to validate

    Returns:
        True if format is valid, False otherwise

    Examples:
        >>> validate_language_format("fr")
        True
        >>> validate_language_format("en-US")
        True
        >>> validate_language_format("fr-medical")
        True
        >>> validate_language_format("fr; DROP TABLE users")
        False
    """
    if not language or not isinstance(language, str):
        return False
    return bool(LANGUAGE_FORMAT_PATTERN.match(language))


def sanitize_url_param(value: str) -> str:
    """
    Sanitize a value for safe URL parameter inclusion.

    SEC-002 FIX: Ensures special characters are properly encoded.

    Args:
        value: Parameter value to sanitize

    Returns:
        URL-safe encoded string
    """
    from urllib.parse import quote
    return quote(str(value), safe='')


# Supported languages with descriptions
SUPPORTED_LANGUAGES = {
    'fr': 'French (Standard)',
    'fr-FR': 'French (Standard)',
    'fr-medical': 'French (Medical with text2num and medical units processing)',
    'en': 'English',
    'en-US': 'English',
    'de': 'German',
    'de-DE': 'German',
    'it': 'Italian',
    'es': 'Spanish',
    'nl': 'Dutch',
    'nl-NL': 'Dutch',
    'pt': 'Portuguese',
    'sv': 'Swedish',
}


# Default configuration values
DEFAULT_CONFIG = {
    'sample_rate': 16000,
    'base_url': 'wss://api-asr.voxist.com/ws',
    'language': 'fr',
    'interim_results': True,
    'connection_timeout': 10.0,
    'heartbeat_interval': 30.0,
    'chunk_duration_ms': 100,
    'stride_overlap_ms': 20,
    'max_reconnect_attempts': 10,
    'reconnect_backoff': 1.0,
    'max_backoff': 30.0,
}
# NOTE: no 'connection_pool_size'. There is no pool - one WebSocket per
# stream, dialed by that stream - and the key survived the rewrite that
# deleted the pool. VoxistSTT still ACCEPTS the argument, deprecated, so
# existing callers keep working; advertising it as a default would suggest
# it still does something.


# Speaker labels on live transcripts: the /ws contract in asr-all,
# docs/contracts/speaker-labels/live-ws.md (version 1).
#: The most speakers the label model tells apart; max_speakers is 1 to this.
DIARIZE_MAX_SPEAKERS = 8
#: The only delivery this plugin asks for. LiveKit's speaker_id sits on the
#: final transcript event itself, so the labels must come WITH the final
#: (the API holds it until they are known) rather than follow it.
DIARIZE_DELIVERY = "with_transcript"
#: The contract's bound on every label wait: the answer to the config message
#: (2.5 s, rounded up), a final held for its labels, and "Done!" held for the
#: last labels.
DIARIZE_LABEL_WAIT_SECONDS = 3.0
