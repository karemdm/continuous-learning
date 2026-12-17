"""The tests of the interface scripts run in Node; in CI a missing Node fails the run instead of skipping.

Locally the script tests skip when Node is not installed. The CI workflow sets ``CL_REQUIRE_NODE=1``, so there
a runner without Node fails here rather than passing with every script test skipped.
"""

import os
import shutil

import pytest

REQUIRED = os.environ.get("CL_REQUIRE_NODE") == "1"


@pytest.mark.skipif(not REQUIRED, reason="Node is required only where CL_REQUIRE_NODE=1 (the CI workflow)")
def test_node_is_installed_where_it_is_required():
    assert shutil.which("node"), (
        "CL_REQUIRE_NODE=1 but Node is not installed: the script tests would all skip"
    )
