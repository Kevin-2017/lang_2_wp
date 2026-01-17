"""
Abstract Base Agent for Navigation

Defines the interface that all navigation agents must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple


class BaseNavAgent(ABC):
    """
    Abstract base class for navigation agents.

    All navigation agents should inherit from this class and implement
    the step method. Task information is passed in __init__.
    """

    @abstractmethod
    def step(self) -> Tuple[bool, Dict]:
        """
        Execute one step of the navigation task.

        Returns:
            Tuple of (success: bool, info_dict: dict)
            - success: True if goal was found, False otherwise
            - info_dict: Dictionary containing:
                - 'camera_topic_name': str - Camera topic to use for task submission
                - 'llm_filter_class_name': str - Class name used in YOLO for task submission
                - 'stop_reason': str - Why agent stopped ('success', 'failure', 'timeout', 'crash', 'other')
                - 'waypoint': dict - Waypoint position and orientation (if applicable)
        """
        pass
