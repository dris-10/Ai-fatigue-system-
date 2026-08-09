"""
Combines blink/PERCLOS and heart-rate signals into a fatigue verdict.

This is a transparent, rules-based scorer (not a black-box ML classifier) so
that a human reviewer can see exactly why a given verdict was reached -
important for anything safety-related. It is a reasonable prototype starting
point, not a validated/certified fatigue-detection algorithm.

Levels:
  NORMAL  - no meaningful indicators of fatigue
  WARNING - one or more indicators trending toward fatigue
  ALERT   - strong indicator(s): high PERCLOS and/or a microsleep event
"""

import config


class FatigueAnalyzer:
    def __init__(self):
        self.last_verdict = "NORMAL"
        self.last_reasons = []

    def evaluate(self, blink_info, hr_info):
        reasons = []
        level = "NORMAL"

        perclos = blink_info["perclos"]
        blink_rate = blink_info["blink_rate_per_min"]
        microsleeps = blink_info["recent_microsleeps"]
        in_microsleep = blink_info["currently_in_microsleep"]

        # --- Microsleep: immediate hard alert regardless of anything else ---
        if in_microsleep:
            level = "ALERT"
            reasons.append("Eyes closed continuously beyond microsleep threshold")
        elif microsleeps > 0:
            level = self._escalate(level, "WARNING")
            reasons.append(f"{microsleeps} microsleep event(s) in the last minute")

        # --- PERCLOS: the most reliable single indicator ---
        if perclos >= config.PERCLOS_ALERT:
            level = self._escalate(level, "ALERT")
            reasons.append(f"PERCLOS {perclos:.0%} >= alert threshold ({config.PERCLOS_ALERT:.0%})")
        elif perclos >= config.PERCLOS_WARNING:
            level = self._escalate(level, "WARNING")
            reasons.append(f"PERCLOS {perclos:.0%} >= warning threshold ({config.PERCLOS_WARNING:.0%})")

        # --- Blink rate: supportive signal only (can go up or down with fatigue) ---
        if blink_rate > config.BLINK_RATE_HIGH:
            level = self._escalate(level, "WARNING")
            reasons.append(f"Elevated blink rate {blink_rate:.0f}/min")
        elif 0 < blink_rate < config.BLINK_RATE_LOW:
            level = self._escalate(level, "WARNING")
            reasons.append(f"Unusually low blink rate {blink_rate:.0f}/min (staring/zoning out)")

        # --- Heart rate: supportive signal only, needs a baseline first ---
        drop_pct = hr_info.get("drop_pct_vs_baseline")
        if drop_pct is not None and drop_pct >= config.HR_DROP_WARNING_PCT:
            level = self._escalate(level, "WARNING")
            reasons.append(
                f"Heart rate down {drop_pct:.0%} vs personal baseline "
                f"({hr_info['bpm']:.0f} vs {hr_info['baseline_bpm']:.0f} bpm)"
            )

        if not reasons:
            reasons.append("All monitored indicators within normal range")

        self.last_verdict = level
        self.last_reasons = reasons
        return {"level": level, "reasons": reasons}

    @staticmethod
    def _escalate(current, candidate):
        order = {"NORMAL": 0, "WARNING": 1, "ALERT": 2}
        return candidate if order[candidate] > order[current] else current
