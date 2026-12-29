"""One fixed S30-P5 preprocessor and one reader query at most. No model selection."""
from . import ordered, page


if __name__ == "__main__":
    page.main(detector=ordered.detect, description=__doc__)
