"""Reference execution plans; applications choose their own explicitly."""
from spectrum.canon import load_canon

MBO_FEE_ROUNDTRIP = load_canon().value("mbo_fee_roundtrip_usd_per_oz")
PLANS = ((12, 8, 120), (24, 12, 300), (40, 20, 600))
