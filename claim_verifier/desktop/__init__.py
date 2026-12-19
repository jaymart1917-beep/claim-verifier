"""Desktop app layer over the claim-verifier pipeline (see app_gui.py).

Nothing in here changes how a report is checked: the worker runs the same
public pieces verify() uses, in a separate process, and reports progress.
"""
