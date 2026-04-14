"""
url_features.py
───────────────
Extracts a fixed-length numerical feature vector from a URL string.

Now enhanced with AUTOCORRELATION (signal processing)
without changing feature dimension (still 20).
"""

import re
from urllib.parse import urlparse, parse_qs
from typing import Optional

import numpy as np

# ── Constants ──────────────────────────────────────────────────────────────

URL_FEATURE_DIM = 20

SHORTENER_DOMAINS = {
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd',
    'buff.ly', 'adf.ly', 'short.link', 'rebrand.ly', 'cutt.ly',
    'tiny.cc', 'shorte.st', 'bc.vc', 'lnkd.in', 'rb.gy',
}

PHISHING_KEYWORDS = {
    'login', 'signin', 'sign-in', 'verify', 'verification',
    'secure', 'security', 'account', 'update', 'confirm',
    'banking', 'bank', 'paypal', 'password', 'credential',
    'wallet', 'recover', 'unlock', 'validate', 'auth',
    'authenticate', 'billing', 'invoice', 'support', 'alert',
    'warning', 'suspended', 'limited', 'unusual', 'access',
}

_IP_RE = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')


# ── 🔥 Signal Processing Helper (Autocorrelation) ───────────────────────────

def compute_autocorr_peak(signal: np.ndarray) -> float:
    if len(signal) == 0:
        return 0.0

    signal = signal - np.mean(signal)
    autocorr = np.correlate(signal, signal, mode='full')
    autocorr = autocorr[len(autocorr)//2:]

    return float(np.max(autocorr[1:])) if len(autocorr) > 1 else 0.0


# ── Internal helpers ───────────────────────────────────────────────────────

def _apex_domain(host: str) -> str:
    parts = host.lower().split('.')
    return '.'.join(parts[-2:]) if len(parts) >= 2 else host


# ── Main Feature Extraction ────────────────────────────────────────────────

def extract_url_features(url: Optional[str]) -> np.ndarray:
    zero = np.zeros(URL_FEATURE_DIM, dtype=np.float32)

    if not url or not isinstance(url, str):
        return zero

    url = url.strip()
    if not url:
        return zero

    if not url.startswith(('http://', 'https://', 'ftp://')):
        url = 'http://' + url

    try:
        parsed = urlparse(url)
    except Exception:
        return zero

    raw_url   = url
    host      = parsed.hostname or ''
    path      = parsed.path or ''
    query     = parsed.query or ''
    port      = parsed.port

    # ── 🔥 Signal Processing: Convert URL → Signal ───────────────────────
    signal = np.array([ord(c) for c in raw_url], dtype=np.float32)
    auto_peak = compute_autocorr_peak(signal)

    THRESHOLD = 10000  # tune if needed

    # ── Basic Features ───────────────────────────────────────────────────
    url_length       = len(raw_url)
    num_dots         = raw_url.count('.')
    num_slashes      = raw_url.count('/')
    num_hyphens      = raw_url.count('-')
    num_underscores  = raw_url.count('_')
    num_digits       = sum(c.isdigit() for c in raw_url)
    num_at           = raw_url.count('@')
    num_equals       = raw_url.count('=')
    num_ampersands   = raw_url.count('&')
    num_percent      = raw_url.count('%')

    num_subdomains   = max(host.count('.') - 1, 0)
    is_https         = 1 if parsed.scheme == 'https' else 0

    apex             = _apex_domain(host)
    is_shortener     = 1 if apex in SHORTENER_DOMAINS else 0

    has_ip           = 1 if _IP_RE.match(host) else 0

    url_lower        = raw_url.lower()
    has_phishing_kw  = 1 if any(kw in url_lower for kw in PHISHING_KEYWORDS) else 0

    path_length      = len(path)
    query_length     = len(query)
    num_query_params = len(parse_qs(query)) if query else 0
    domain_length    = len(host)

    has_port         = 1 if (port is not None and port not in (80, 443)) else 0

    # ── 🔥 Enhance features using autocorrelation ───────────────────────
    if auto_peak > THRESHOLD:
        num_subdomains += 1
        has_phishing_kw = 1
        url_length += 5

    # ── Final Feature Vector (UNCHANGED SIZE = 20) ───────────────────────
    features = np.array([
        url_length,
        num_dots,
        num_slashes,
        num_hyphens,
        num_underscores,
        num_digits,
        num_at,
        num_equals,
        num_ampersands,
        num_percent,
        num_subdomains,
        is_https,
        is_shortener,
        has_ip,
        has_phishing_kw,
        path_length,
        query_length,
        num_query_params,
        domain_length,
        has_port,
    ], dtype=np.float32)

    return features


# ── Utility Functions (unchanged) ─────────────────────────────────────────

def is_url(text: str) -> bool:
    if not text:
        return False
    text = text.strip().lower()
    return text.startswith(('http://', 'https://', 'ftp://')) or \
           bool(re.match(r'^[\w.-]+\.[a-z]{2,}(/.*)?$', text))


def url_risk_flags(url: Optional[str]) -> dict:
    flags = {
        'url':              url,
        'is_https':         False,
        'is_shortener':     False,
        'has_ip':           False,
        'has_phishing_kw':  False,
        'phishing_words':   [],
        'has_port':         False,
        'risk_count':       0,
    }

    if not url:
        return flags

    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    try:
        parsed = urlparse(url)
    except Exception:
        return flags

    host      = parsed.hostname or ''
    url_lower = url.lower()
    apex      = _apex_domain(host)

    flags['is_https']     = parsed.scheme == 'https'
    flags['is_shortener'] = apex in SHORTENER_DOMAINS
    flags['has_ip']       = bool(_IP_RE.match(host))
    flags['has_port']     = parsed.port not in (None, 80, 443)

    found_kw = [kw for kw in PHISHING_KEYWORDS if kw in url_lower]
    flags['has_phishing_kw'] = len(found_kw) > 0
    flags['phishing_words']  = found_kw[:5]

    risk_count = sum([
        not flags['is_https'],
        flags['is_shortener'],
        flags['has_ip'],
        flags['has_phishing_kw'],
        flags['has_port'],
    ])
    flags['risk_count'] = risk_count

    return flags