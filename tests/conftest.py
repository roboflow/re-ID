# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Setup shared by all tests."""

import matplotlib

# Draw without a window system: the default backend on Windows opens Tk windows, and Tk at times fails to start in CI
matplotlib.use("Agg")
