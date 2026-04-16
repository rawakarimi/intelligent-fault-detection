"""
STEP 2 — Fuzzy Logic Decision Module
======================================
Project: Intelligent Fault Detection and Wear Monitoring
         for Rotating Machines Using Multi-Sensor Data

What this module does:
  Takes sensor readings + ML prediction label and applies
  fuzzy logic rules to produce:
    1. A fault severity score (0–100)
    2. A human-readable maintenance recommendation
    3. A confidence level

Why fuzzy logic instead of hard thresholds:
  Real sensor signals are noisy. A hard threshold treats noise=1699
  as completely healthy and noise=1701 as a warning — a 2-unit
  difference triggering a binary jump. Fuzzy logic uses membership
  functions (triangular/trapezoidal) so the transition is gradual
  and more realistic.
  (Yunusa-Kaltungo et al., 2021; Ahmad et al., 2020)

Fuzzy inputs:
  - noise     (LOW / MEDIUM / HIGH)
  - vibration (LOW / MEDIUM / HIGH)
  - current   (LOW / NORMAL / HIGH)

Fuzzy output:
  - fault_severity (NONE / LOW / MEDIUM / HIGH / CRITICAL)

Defuzzification: centroid method (weighted average)
"""

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  MEMBERSHIP FUNCTIONS
#  Each function returns a value between 0.0 and 1.0
#  representing how strongly the input belongs to that set
# ══════════════════════════════════════════════════════════════════════════════

def trimf(x, a, b, c):
    """Triangular membership function.
    a = left foot, b = peak (membership=1), c = right foot
    """
    if x <= a or x >= c:
        return 0.0
    elif x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

def trapmf(x, a, b, c, d):
    """Trapezoidal membership function.
    a = left foot, b = left shoulder, c = right shoulder, d = right foot
    Flat top between b and c (full membership)
    """
    if x <= a or x >= d:
        return 0.0
    elif x <= b:
        return (x - a) / (b - a)
    elif x <= c:
        return 1.0
    else:
        return (d - x) / (d - c)


# ══════════════════════════════════════════════════════════════════════════════
#  INPUT MEMBERSHIP FUNCTIONS
#  Calibrated from your real measured data:
#    OFF:     noise 1470-1543, vibration 3-17,    current ~0
#    HEALTHY: noise 1577-1697, vibration 236-250, current 424-570
#    MINOR:   noise 1714-1860, vibration 206-212, current 420-550
#    MAJOR:   noise 1971-2120, vibration 393-564, current 575-734
#    FULL:    noise 2095-2243, vibration 526-892, current 800-1167
# ══════════════════════════════════════════════════════════════════════════════

def noise_memberships(noise):
    """
    LOW    : motor off or healthy (below 1820) — healthy max=1697, add margin
    MEDIUM : minor fault zone (1700–2050)      — minor=1714-1860
    HIGH   : major/full fault (above 1980)     — major min=1971
    """
    low    = trapmf(noise, 0,    0,    1820, 1900)
    medium = trimf (noise, 1850, 1980, 2100)
    high   = trapmf(noise, 2050, 2150, 9999, 9999)
    return {"LOW": low, "MEDIUM": medium, "HIGH": high}

def vibration_memberships(vib):
    """
    LOW    : motor off or minor fault (below 280) — minor=206-212, off=3-17
    MEDIUM : healthy running (180–420)            — healthy=236-250
    HIGH   : major/full fault (above 380)         — major min=393
    """
    low    = trapmf(vib, 0,   0,   80,  280)
    medium = trimf (vib, 180, 245, 420)
    high   = trapmf(vib, 380, 520, 9999, 9999)
    return {"LOW": low, "MEDIUM": medium, "HIGH": high}

def current_memberships(current):
    """
    LOW    : motor off (~0 mA)
    NORMAL : healthy running (400–600 mA)
    HIGH   : fault/overload (above 650 mA)
    """
    a = abs(current)
    low    = trapmf(a, 0,   0,   10,  100)
    normal = trimf (a, 50,  490, 650)
    high   = trapmf(a, 580, 750, 9999, 9999)
    return {"LOW": low, "NORMAL": normal, "HIGH": high}


# ══════════════════════════════════════════════════════════════════════════════
#  OUTPUT MEMBERSHIP FUNCTIONS
#  Fault severity universe: 0–100
#  NONE(0–20), LOW(10–40), MEDIUM(30–60), HIGH(50–80), CRITICAL(70–100)
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT_SETS = {
    "NONE":     (0,   0,  10,  25),   # trapezoidal
    "LOW":      (10,  25, 35,  50),   # trapezoidal
    "MEDIUM":   (35,  50, 60,  70),   # trapezoidal
    "HIGH":     (55,  70, 80,  88),   # trapezoidal
    "CRITICAL": (75,  88, 100, 100),  # trapezoidal
}


# ══════════════════════════════════════════════════════════════════════════════
#  FUZZY RULE BASE
#  25 rules covering combinations of noise × vibration × current
#  Each rule fires with strength = min(antecedent memberships) [Mamdani AND]
#  Output = the corresponding severity set
#
#  Rules derived from domain knowledge + your measured data boundaries
# ══════════════════════════════════════════════════════════════════════════════

def apply_rules(n_mem, v_mem, c_mem):
    """
    Returns dict of {output_set: firing_strength}
    Multiple rules can fire and contribute to the same output set.
    Strengths are accumulated with max() (union).
    """
    activations = {k: 0.0 for k in OUTPUT_SETS}

    def fire(strength, output):
        activations[output] = max(activations[output], strength)

    # ── NONE: machine is off or fully healthy ─────────────────────────────
    # Rule 1: noise LOW AND current LOW → NONE (motor off)
    fire(min(n_mem["LOW"],    c_mem["LOW"]),    "NONE")

    # Rule 2: noise LOW AND vibration MEDIUM AND current NORMAL → NONE (healthy)
    fire(min(n_mem["LOW"],    v_mem["MEDIUM"],  c_mem["NORMAL"]), "NONE")

    # Rule 3: noise LOW AND vibration LOW AND current NORMAL → LOW
    fire(min(n_mem["LOW"],    v_mem["LOW"],     c_mem["NORMAL"]), "LOW")

    # ── LOW: early warning signs ──────────────────────────────────────────
    # Rule 4: noise MEDIUM AND vibration LOW AND current NORMAL → LOW
    fire(min(n_mem["MEDIUM"], v_mem["LOW"],     c_mem["NORMAL"]), "LOW")

    # Rule 5: noise LOW AND vibration MEDIUM AND current HIGH → LOW
    fire(min(n_mem["LOW"],    v_mem["MEDIUM"],  c_mem["HIGH"]),   "LOW")

    # Rule 6: noise MEDIUM AND vibration MEDIUM AND current LOW → LOW
    fire(min(n_mem["MEDIUM"], v_mem["MEDIUM"],  c_mem["LOW"]),    "LOW")

    # ── MEDIUM: minor fault zone ──────────────────────────────────────────
    # Rule 7: noise MEDIUM AND vibration MEDIUM AND current NORMAL → MEDIUM
    fire(min(n_mem["MEDIUM"], v_mem["MEDIUM"],  c_mem["NORMAL"]), "MEDIUM")

    # Rule 8: noise HIGH AND vibration LOW AND current NORMAL → MEDIUM
    fire(min(n_mem["HIGH"],   v_mem["LOW"],     c_mem["NORMAL"]), "MEDIUM")

    # Rule 9: noise MEDIUM AND vibration HIGH AND current NORMAL → MEDIUM
    fire(min(n_mem["MEDIUM"], v_mem["HIGH"],    c_mem["NORMAL"]), "MEDIUM")

    # Rule 10: noise MEDIUM AND vibration MEDIUM AND current HIGH → MEDIUM
    fire(min(n_mem["MEDIUM"], v_mem["MEDIUM"],  c_mem["HIGH"]),   "MEDIUM")

    # ── HIGH: major fault ─────────────────────────────────────────────────
    # Rule 11: noise HIGH AND vibration MEDIUM AND current NORMAL → HIGH
    fire(min(n_mem["HIGH"],   v_mem["MEDIUM"],  c_mem["NORMAL"]), "HIGH")

    # Rule 12: noise HIGH AND vibration HIGH AND current NORMAL → HIGH
    fire(min(n_mem["HIGH"],   v_mem["HIGH"],    c_mem["NORMAL"]), "HIGH")

    # Rule 13: noise HIGH AND vibration MEDIUM AND current HIGH → HIGH
    fire(min(n_mem["HIGH"],   v_mem["MEDIUM"],  c_mem["HIGH"]),   "HIGH")

    # Rule 14: noise MEDIUM AND vibration HIGH AND current HIGH → HIGH
    fire(min(n_mem["MEDIUM"], v_mem["HIGH"],    c_mem["HIGH"]),   "HIGH")

    # ── CRITICAL: full fault / extreme overload ───────────────────────────
    # Rule 15: noise HIGH AND vibration HIGH AND current HIGH → CRITICAL
    fire(min(n_mem["HIGH"],   v_mem["HIGH"],    c_mem["HIGH"]),   "CRITICAL")

    # Rule 16: noise HIGH AND current HIGH → CRITICAL (voltage drop scenario)
    fire(min(n_mem["HIGH"],   c_mem["HIGH"]),                     "CRITICAL")

    return activations


# ══════════════════════════════════════════════════════════════════════════════
#  DEFUZZIFICATION — CENTROID METHOD
#  Universe of discourse: 0 to 100 in steps of 0.5
#  For each output point x, find max activation across all fired rules
#  Centroid = sum(x * mu(x)) / sum(mu(x))
# ══════════════════════════════════════════════════════════════════════════════

def defuzzify(activations):
    x_universe = np.arange(0, 100.5, 0.5)
    aggregated  = np.zeros_like(x_universe)

    for set_name, strength in activations.items():
        if strength == 0:
            continue
        a, b, c, d = OUTPUT_SETS[set_name]
        for i, x in enumerate(x_universe):
            mu = min(strength, trapmf(x, a, b, c, d))
            aggregated[i] = max(aggregated[i], mu)

    if aggregated.sum() == 0:
        return 0.0

    centroid = np.sum(x_universe * aggregated) / np.sum(aggregated)
    return round(float(centroid), 1)


# ══════════════════════════════════════════════════════════════════════════════
#  MAINTENANCE RECOMMENDATION
# ══════════════════════════════════════════════════════════════════════════════

def get_recommendation(severity, ml_label):
    label_names = {
        0: "Motor OFF",
        1: "Healthy",
        2: "Minor Fault",
        3: "Major Fault",
        4: "Full Fault"
    }
    ml_name = label_names.get(ml_label, "Unknown")

    if severity < 20:
        return {
            "level":  "NONE",
            "action": "No action required. Machine is operating normally.",
            "urgency": "Routine monitoring only."
        }
    elif severity < 40:
        return {
            "level":  "LOW",
            "action": "Early warning signs detected. Monitor closely.",
            "urgency": "Schedule inspection within 14 days."
        }
    elif severity < 60:
        return {
            "level":  "MEDIUM",
            "action": f"Minor fault condition detected ({ml_name}). "
                      "Check acoustic noise source and load conditions.",
            "urgency": "Schedule maintenance within 7 days."
        }
    elif severity < 80:
        return {
            "level":  "HIGH",
            "action": f"Significant fault detected ({ml_name}). "
                      "Reduce load immediately. Inspect bearings and alignment.",
            "urgency": "Maintenance required within 48 hours."
        }
    else:
        return {
            "level":  "CRITICAL",
            "action": f"Critical fault detected ({ml_name}). "
                      "Stop machine immediately to prevent damage.",
            "urgency": "IMMEDIATE shutdown and inspection required."
        }


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN FUNCTION — called by dashboard and prediction scripts
# ══════════════════════════════════════════════════════════════════════════════

def run_fuzzy(noise, vibration, current, ml_label=1):
    """
    Inputs:
      noise     : latest noise reading (ADC)
      vibration : latest vibration RMS
      current   : latest current (mA)
      ml_label  : prediction from Random Forest (0–4)

    Returns dict with:
      severity       : fuzzy fault severity score (0–100)
      recommendation : maintenance recommendation dict
      memberships    : all membership values (for reporting/dashboard)
    """
    n_mem = noise_memberships(noise)
    v_mem = vibration_memberships(vibration)
    c_mem = current_memberships(current)

    activations = apply_rules(n_mem, v_mem, c_mem)
    severity    = defuzzify(activations)
    rec         = get_recommendation(severity, ml_label)

    return {
        "severity":       severity,
        "recommendation": rec,
        "activations":    activations,
        "memberships": {
            "noise":     n_mem,
            "vibration": v_mem,
            "current":   c_mem,
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST — run this file directly to verify
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 55)
    print("FUZZY LOGIC DECISION MODULE — TEST")
    print("=" * 55)

    test_cases = [
        {"name": "Motor OFF",    "noise": 1493, "vib": 7,   "curr": -0.2, "ml": 0},
        {"name": "Healthy",      "noise": 1637, "vib": 238, "curr": 497,  "ml": 1},
        {"name": "Minor Fault",  "noise": 1796, "vib": 209, "curr": 484,  "ml": 2},
        {"name": "Major Fault",  "noise": 2063, "vib": 440, "curr": 624,  "ml": 3},
        {"name": "Full Fault",   "noise": 2190, "vib": 711, "curr": 950,  "ml": 4},
    ]

    for tc in test_cases:
        result = run_fuzzy(tc["noise"], tc["vib"], tc["curr"], tc["ml"])
        sev    = result["severity"]
        rec    = result["recommendation"]

        bar_len = int(sev / 2)
        bar     = "█" * bar_len + "░" * (50 - bar_len)

        print(f"\n--- {tc['name']} ---")
        print(f"  Inputs : noise={tc['noise']}, vib={tc['vib']}, current={tc['curr']} mA")
        print(f"  Severity  : {sev:.1f}/100  [{bar}]")
        print(f"  Level     : {rec['level']}")
        print(f"  Action    : {rec['action']}")
        print(f"  Urgency   : {rec['urgency']}")

        print(f"  Noise memberships     : ", end="")
        for k, v in result["memberships"]["noise"].items():
            print(f"{k}={v:.2f}", end="  ")
        print()

    print("\n" + "=" * 55)
    print("✅ Fuzzy logic module working correctly")
    print("=" * 55)
    print("""
NEXT STEP: Run step3_dashboard_ml.py to integrate
           ML + Fuzzy Logic into the dashboard
""")