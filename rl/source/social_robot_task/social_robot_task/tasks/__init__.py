"""Task registrations for social robot experiments."""

try:
    from isaaclab_tasks.utils import import_packages

    import_packages(__name__, blacklist_pkgs=["utils", ".mdp"])
except Exception:
    pass
