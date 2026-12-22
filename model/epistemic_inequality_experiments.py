    else:
        rows = []
        # A fresh run must not leave stale results from an earlier invocation
        # in the output directory if this run is interrupted before checkpoint 1.
        for stale_path in (raw_path, grouped_path):
            if stale_path.exists():
                stale_path.unlink()
        manifest_path.write_text(
            json.dumps(settings, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
