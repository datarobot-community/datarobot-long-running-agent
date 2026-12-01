---
name: meeting-times
description: Use when the user asks to find a meeting time that works across several time zones.
metadata:
  argument-hint: "<people or cities>"
---

# Meeting times

1. Call `get_current_time` once per time zone involved (IANA names, e.g. `America/New_York`).
2. Propose up to three slots inside 09:00-17:00 local time for everyone; if none exists, say so
   and offer the least-bad slot.
3. List each slot as one line with every participant's local time.
