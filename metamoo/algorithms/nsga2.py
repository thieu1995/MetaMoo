from metamoo.algorithms.nsga1 import NSGA1
from metamoo.core.selector import Nsga2Selector


class NSGA2(NSGA1):
    """Non-dominated sorting with front-local crowding distance."""

    selector_type = Nsga2Selector
