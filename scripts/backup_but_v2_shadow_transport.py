#!/usr/bin/env python3
"""Shadow-only transport retry; do not change preregistered A01 code."""
import argparse
import json
import os
from pathlib import Path
import time
import requests
from backup_but_v2_state import Store, PREFIX, authenticated_store as frozen_store, backup


class RetryStore(Store):
    def download(self, asset_id):
        for attempt in range(4):
            try:
                return super().download(asset_id)
            except requests.HTTPError as error:
                if attempt == 3 or error.response is None or error.response.status_code not in {429, 500, 502, 503, 504}:
                    raise
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
            time.sleep(2 ** attempt)


def authenticated_store(prefix=PREFIX):
    original = frozen_store(prefix)
    return RetryStore(original.session, os.environ.get(
        "GITHUB_REPOSITORY", "mazalazop/nhl-value-betting-model"), prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(backup(authenticated_store(), args.state,
                            os.environ["GITHUB_SHA"], os.environ["GITHUB_RUN_ID"])))
