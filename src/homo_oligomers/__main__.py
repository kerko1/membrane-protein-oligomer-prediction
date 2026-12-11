"""Allow ``python -m homo_oligomers``."""

import sys

from .cli import main

sys.exit(main())
