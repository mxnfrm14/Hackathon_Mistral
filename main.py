"""Entry point: checks that every external service is reachable."""

import sys

from ration.services import main

if __name__ == "__main__":
    sys.exit(main())
