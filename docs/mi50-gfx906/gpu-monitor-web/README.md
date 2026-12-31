# MI50 GPU Monitor (port 8075)

The card-only web page that already runs on the rig. It was taken into this repository
**unmodified** on 2026-12-31, so the tree says what the machine actually runs. Verified by
hash, working copy and rig agree byte for byte:

| file | bytes | sha256 (both sides) |
|---|---|---|
| `monitor.py` | 2417 | `1c424ea48e00c1ae100b15af343055d714d5d8269232d703e9ea33f81393e7af` |
| `index.html` | 6016 | `7a5f25613c2ca6a3fc3eca30e7cdaea0b9e1be7311ca8d56a841201d8258f1b5` |

On the rig: `/opt/mi50-monitor/`, started at boot by systemd (`mi50-monitor.service`, enabled).
The unit is kept verbatim at `../launchers/mi50-gpu-web.service`: `DynamicUser=yes`,
`ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `MONITOR_PORT=8075`.

## What it answers

GPU busy %, VRAM used and total, power draw against the cap, core and HBM clock, the three named
temperatures (edge / junction / HBM2) each with a five-minute trend, busy and power as a share of
the limit, PCIe link speed and width. It picks the temperatures by `temp*_label`, which is why
this repository reads them that way too - that page was the one doing it correctly.

## What it does not do

**It acts on nothing.** The page colours a warning at edge 85 °C, junction 95 °C and HBM 85 °C,
and the small print says so ("Keine automatische Abschaltung"). The engine guard in this
repository (`../launchers/tempwatch`) stops the engine at junction 95 °C and HBM 89 °C. Those are
different numbers, and one of them is a colour while the other is a kill: do not read this page as
the safety net.

It also knows nothing about the engine: no tok/s, no expert hit rate, no context fill, no request
list. For that use `dashboard.py` or `strata_ui.py`, which listen on 8124. 8075 and 8124 are
different ports, so this page and either of those can run at the same time.

## Two things read in the code and not measured

- `monitor.py` defaults to `GPU_PCI=0000:05:00.0`, which is not this rig's MI50 (that is
  `0000:07:00.0`). It still works because a vendor check falls back to the first AMD device it
  finds. With a second AMD card in the box that fallback chooses by directory order, not by which
  card serves the model - so set `GPU_PCI=0000:07:00.0` explicitly rather than relying on it.
- It binds `0.0.0.0` (`MONITOR_BIND`) with no key. Metrics only, but readable by anything on the
  LAN; the systemd unit at least runs it as a throwaway user with a read-only system view.

## Running it without systemd (another machine)

    python3 monitor.py                      # 0.0.0.0:8075
    MONITOR_PORT=8076 GPU_PCI=0000:07:00.0 python3 monitor.py
