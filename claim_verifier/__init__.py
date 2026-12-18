"""claim-verifier: check whether a report's claims are supported by its cited sources."""

__version__ = "0.1.0"


def verify(report_path, out_dir=None, config=None, **kwargs):
    """Verify every cited claim in `report_path`. See `claim_verifier.pipeline.verify`."""
    from .pipeline import verify as _verify
    return _verify(report_path, out_dir=out_dir, config=config, **kwargs)


__all__ = ["verify", "__version__"]
