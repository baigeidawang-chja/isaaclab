"""Pre-implementation synthetic_offline oracles. No product imports."""
FRONT_M = (1.4770, 1.4847, 1.4924)
RHO = (.50, .55, .60)
ENTRIES = (1.4000, 1.4000, 1.4000)
MISALIGNED_M = 1.4077
ERROR_M = .00708
BOUNDS_M = (1.39292, 1.40708)
OBSERVED = ((1.10, 1.25), (1.40, 1.45))
BLANK = ((1., 1.10), (1.25, 1.40), (1.45, 1.50))
LENGTHS = (.20, .30)
# One approach in each chain. 100 request, 101 revoked, 180 handoff, 184 expired.
REVERSE = {"expiry": (181, 183), "cancel": (), "close": (181,), "missing_ack": ()}
# No STOP or ACK for a traversable anomaly. Recovery alone is not passage.
PASSAGE = ("NORMAL_ONCE", "ANOMALY_PASSED", "UNKNOWN")
