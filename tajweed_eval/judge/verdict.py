"""Verdict labels. Only accept and reject are decisions; everything else is a reason not to decide."""
ACCEPT, UNCERTAIN, REJECT = "accept", "uncertain", "reject"
NOT_JUDGED = "not_judged"        # a quality flag stopped the slot before any score or threshold
SUPPRESSED = "suppressed"        # an upstream failure on the same sound explains it (see attribution.py)
DECISIVE = (ACCEPT, REJECT)
