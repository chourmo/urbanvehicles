"""Vehicles in the city: parking and fleet."""

import logging

from .calibration import Calibration, ipf
from .demand import (
    cars_outside,
    draw_households,
    garage_classes,
    split_two_plus,
)
from .detections import count_detections
from .fleet import Fleet
from .matching import match_supply_demand, match_supply_demand_probabilistic
from .parking import OSM_TAGS, Parking
from .streets import attach_to_streets
from .supply import add_observed, conflate, private_places, supply_points

__all__ = [
    "OSM_TAGS",
    "Calibration",
    "Fleet",
    "Parking",
    "add_observed",
    "attach_to_streets",
    "cars_outside",
    "conflate",
    "count_detections",
    "draw_households",
    "garage_classes",
    "ipf",
    "match_supply_demand",
    "match_supply_demand_probabilistic",
    "private_places",
    "split_two_plus",
    "supply_points",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
