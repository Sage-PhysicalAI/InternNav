def navigation_metric_means(*, sucs, spls, oss, nes, ndtws=None) -> dict:
    """Average each navigation metric over its own samples, returning zero for an empty tensor."""
    metrics = {"sucs_all": sucs, "spls_all": spls, "oss_all": oss, "nes_all": nes}
    if ndtws is not None:
        metrics["ndtws_all"] = ndtws
    return {name: float(values.mean().item()) if values.numel() else 0.0 for name, values in metrics.items()}
