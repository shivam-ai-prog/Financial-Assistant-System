"""apply_xbrl_patch.py - hooks xbrl_metrics.py into analytics.py (idempotent, anchor-checked, keeps a .bak).
Run once from the project folder:  python -X utf8 apply_xbrl_patch.py
"""
import re
import shutil
import sys
from pathlib import Path

p = Path("analytics.py")
s = p.read_text(encoding="utf-8")
if "xbrl_metrics" in s:
    print("analytics.py already uses xbrl_metrics - nothing to do.")
    sys.exit(0)

A1 = "def compute_filing_metrics(filing: dict) -> list[tuple]:"
A2 = "def ensure_metrics() -> int:"
if s.count(A1) != 1 or s.count(A2) != 1 or not re.search(r"^EXTRACT_VERSION = \d+", s, re.M):
    sys.exit("Anchors not found in analytics.py - nothing was changed. Send me the file.")

WRAPPER = '''def compute_filing_metrics(filing: dict) -> list[tuple]:
    """XBRL first (exact, label-free). The text extractor + AI fallback only run for what XBRL could not supply.
    Banks keep their own extractor (bank_metrics) for now."""
    try:
        import xbrl_metrics
        texts = _filing_text_candidates(filing)
        if texts:
            try:
                import bank_metrics
                if bank_metrics.looks_like_bank(texts[0]):
                    return _compute_filing_metrics_text(filing)
            except ImportError:
                pass
        xrows = xbrl_metrics.rows_for(filing, texts)
        if xbrl_metrics.sufficient(xrows, filing["form_type"]):
            model.log.info("metrics: %s %s from XBRL (%d numbers)", filing["ticker"], filing["form_type"], len(xrows))
            return xrows
        return xbrl_metrics.merge(_compute_filing_metrics_text(filing), xrows)
    except Exception as e:
        model.log.warning("XBRL step skipped (%s) - using text extraction", e)
        return _compute_filing_metrics_text(filing)


'''
shutil.copy(p, "analytics.py.xbrl.bak")
s = s.replace(A1, "def _compute_filing_metrics_text(filing: dict) -> list[tuple]:")
s = s.replace(A2, WRAPPER + A2)
s = re.sub(r"^EXTRACT_VERSION = \d+", "EXTRACT_VERSION = 7", s, count=1, flags=re.M)   # re-read every stored filing once
p.write_text(s, encoding="utf-8")
print("analytics.py patched (backup: analytics.py.xbrl.bak). Restart the app to re-read your filings via XBRL.")