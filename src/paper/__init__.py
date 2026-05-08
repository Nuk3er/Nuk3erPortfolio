class PaperLedger:
    """Phase 4 placeholder: paper-fill execution + P&L tracking.

    Simulates fills at the current best price on Polymarket's CLOB, tracks
    position, mark-to-market value, and realized P&L. No real orders.
    """

    def record_fill(self, *args, **kwargs):
        raise NotImplementedError("PaperLedger is scheduled for Phase 4.")
