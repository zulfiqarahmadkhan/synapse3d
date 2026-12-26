"""Weather, fire, water and other effects that run for as long as the video does."""

from .particles import Particles, confetti, fire, fountain, rain, smoke, snow, sparks
from .water import Water

__all__ = ["Particles", "Water", "confetti", "fire", "fountain", "rain", "smoke", "snow", "sparks"]
