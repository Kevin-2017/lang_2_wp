"""
Multi-Object Navigation Waypoint Agent

Navigates through a map to find target objects within a time budget,
using a pre-loaded object map with centroid locations.

Inherits from BaseNavAgent and implements step() to handle
one navigation task at a time.

Two-stage LLM selection:
1. Stage 1: Given goal description, select which object category to navigate to
2. Stage 2: Given selected category, select which specific instance (based on confidence/position)

Expected object map format (dets.json):
[
    {
        "object_name": "chair",
        "confidence": 0.87,
        "centroid": {"x": 5.47, "y": -1.10, "z": 0.37}
    },
    ...
]
"""

import json
import re
import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

from lang_2_wp.agent.base_agent import BaseNavAgent
from lang_2_wp.utils.llm import LLM
from icecream import ic

@dataclass
class ObjectInstance:
    """Represents a single object instance from the object map."""
    object_name: str
    centroid: Tuple[float, float, float]  # x, y, z
    confidence: float
    index: int  # Original index in the detections list


@dataclass
class Waypoint:
    """Waypoint in ROS geometry_msgs/PoseStamped compatible format."""
    x: float
    y: float
    z: float
    # Orientation (quaternion) - default to no rotation
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0

    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return {
            "position": {"x": self.x, "y": self.y, "z": self.z},
            "orientation": {"x": self.qx, "y": self.qy, "z": self.qz, "w": self.qw}
        }


class WaypointAgent(BaseNavAgent):
    """
    Agent that plans waypoints for object navigation.

    Inherits from BaseNavAgent and implements step() to handle
    one navigation task at a time. Uses a two-stage LLM approach:
    1. Select object category based on goal description
    2. Select specific instance based on confidence and position
    """

    def __init__(
        self,
        object_map_path: str,
        sim_type: str,
        goal_description: str,
        goal_category: str,
        task_description: str,
        current_goal_idx: int,
        current_task_timestamp: float,
        remaining_time: float,
        llm: Optional[LLM] = None,
        time_buffer: float = 5.0,
    ):
        """
        Initialize the waypoint agent.

        Args:
            object_map_path: Path to dets.json file
            sim_type: Simulator type ('habitat' or 'isaac')
            goal_description: Description of the goal to navigate to (e.g., "a big red bed")
            goal_category: Category of the goal (e.g., 'bed', 'chair')
            task_description: Description of the current task (currently unused)
            current_goal_idx: Index of the current goal in the goal list
            current_task_timestamp: Timestamp when the task started (in seconds)
            remaining_time: Remaining time for the task in seconds
            llm: LLM instance (defaults to Qwen3-VL via DEFAULT_LLM_CONFIG)
            time_buffer: Time buffer before max_time to signal done
        """
        self.llm = llm if llm is not None else LLM()
        self.object_map_path = object_map_path
        self.time_buffer = time_buffer

        # Task info
        self.sim_type = sim_type
        self.goal_description = goal_description
        self.goal_category = goal_category
        self.task_description = task_description
        self.current_goal_idx = current_goal_idx
        self.current_task_timestamp = current_task_timestamp
        self.remaining_time = remaining_time

        self.waypoint_history: List[Waypoint] = []
        self._selected_category: Optional[str] = None
        self._selected_instances: List[ObjectInstance] = []

        # Load object map - stores list of instances per object type
        self.object_map = self._load_object_map(self.object_map_path)

    def _get_current_position(self) -> Tuple[float, float, float]:
        """Get the current robot position (x, y, z)."""
        # TODO(NAV): have a function call to get actual current position from simulator
        # For now, return (0,0,0) for dummy testing
        return (0.0, 0.0, 0.0)  # Default starting position
    
    def _walk_to_waypoint(self, waypoint: Waypoint) -> bool:
        """Command the robot to walk to the specified waypoint."""
        # TODO(NAV): Implement actual navigation command to move robot to waypoint
        # expected ruturn is True if reached, False otherwise
        #     Returns:
        # Tuple of (success: bool, info_dict: dict)
        # - success: True if goal was found, False otherwise
        # - info_dict: Dictionary containing:
        #     - 'camera_topic_name': str - Camera topic to use for task submission
        #     - 'llm_filter_class_name': str - Class name used in YOLO for task submission
        #     - 'stop_reason': str - Why agent stopped ('success', 'failure', 'timeout', 'crash', 'other')
        # For now, just log and return True for dummy testing
        
        # ic(f"Walking to waypoint: {waypoint}")
        # dummy implementation
        return (True, {"camera_topic_name": f'/{self.sim_type}/camera/rgb',
                       "llm_filter_class_name": self.goal_category,
                       "stop_reason": 'success'})
        
    def _reset_nav2(self) -> bool:
        """Reset the nav2 navigation stack."""
        # TODO(NAV): Implement actual nav2 reset command
        # This should cancel any ongoing navigation and reset the navigation state
        # ic("Resetting nav2 navigation stack")
        return True

    def reset(self) -> None:
        """
        Reset the agent state for a new task.

        Clears selected category/instances and resets nav2.
        Also reloads the object map to restore all instances. for now keep the selected instance
        """
        self._selected_category = None
        # self._selected_instances = []
        # self.waypoint_history = []

        # Reload object map to restore all instances
        self.object_map = self._load_object_map(self.object_map_path)

        # Reset nav2 navigation stack
        self._reset_nav2()

        # ic("Agent state reset complete")

    def _get_remaining_time(self) -> float:
        """Get remaining time for the task."""
        elapsed = time.time() - self.current_task_timestamp
        return max(0.0, self.remaining_time - elapsed)

    def _load_object_map(self, path: str) -> Dict[str, List[ObjectInstance]]:
        """
        Load and parse the object map JSON file.

        Returns:
            Dict mapping object_name (lowercase) to list of ObjectInstance
        """
        with open(path, 'r') as f:
            data = json.load(f)

        object_map: Dict[str, List[ObjectInstance]] = {}
        objects_list = data if isinstance(data, list) else data.get("objects", [])

        for idx, obj in enumerate(objects_list):
            name = obj.get("object_name", obj.get("name", f"object_{idx}"))
            centroid = obj.get("centroid", {})

            instance = ObjectInstance(
                object_name=name,
                centroid=(
                    centroid.get("x", 0.0),
                    centroid.get("y", 0.0),
                    centroid.get("z", 0.0)
                ),
                confidence=obj.get("confidence", 1.0),
                index=idx
            )

            name_lower = name.lower()
            if name_lower not in object_map:
                object_map[name_lower] = []
            object_map[name_lower].append(instance)

        return object_map

    def _build_category_selection_prompt(self) -> str:
        """
        Stage 1: Build prompt to select which object category to navigate to.
        Lists all available object categories in the map.
        """
        # Get unique categories with their counts
        category_info = []
        categories = list(self.object_map.keys())

        for idx, category in enumerate(categories):
            count = len(self.object_map[category])
            category_info.append(f"{idx}: {category} ({count} instances)")

        current_pos = self._get_current_position()

        prompt = f"""You are a navigation planner for a robot searching for an object.
Goal: Find "{self.goal_description}" (category hint: {self.goal_category})
Current robot position: ({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f})
Available object categories in the map:
{chr(10).join(category_info)}

Which object category should the robot navigate to in order to find "{self.goal_description}"?

Consider:
1. If the goal category "{self.goal_category}" exists in the map, it's likely the best choice
2. If not, think about which detected object would be near or similar to the target (e.g., toothbrush near sink)
You could reason step by step about which category to choose.
Your final answer MUST be the category index number in a box like this: [0] or [1] or [2] etc.
"""
        return prompt

    def _build_instance_selection_prompt(self, selected_category: str) -> str:
        """
        Stage 2: Build prompt to select which specific instance to navigate to.
        Lists confidence and position info for instances of the selected category.
        """
        instances = self.object_map.get(selected_category.lower(), [])
        self._selected_instances = instances

        if not instances:
            return ""

        instance_info = []
        current_pos = self._get_current_position()

        for idx, inst in enumerate(instances):
            instance_info.append(
                f"{idx}: instance {inst.index} - "
                f"position: ({inst.centroid[0]:.2f}, {inst.centroid[1]:.2f}, {inst.centroid[2]:.2f}), "
                f"confidence: {inst.confidence:.2f}"
            )

        prompt = f"""You are a navigation planner for a robot searching for an object.
Goal: Find "{self.goal_description}"
Selected object category: {selected_category}
Current robot position: ({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f})

Available instances of "{selected_category}":
{chr(10).join(instance_info)}

Which instance should the robot navigate to?
Consider:
1. Higher confidence means the detection is more reliable
2. Position relative to current robot position
you could reason step by step about which instance to choose.
Your final answer MUST be the instance index number in a box like this: [0] or [1] or [2] etc.
"""
        return prompt

    def _parse_llm_response(self, response: str) -> int:
        """Parse LLM response to extract selected index from [number] box format."""
        response = response.strip()

        boxed_matches = re.findall(r'\[(\d+)\]', response)
        if boxed_matches:
            return int(boxed_matches[-1])

        try:
            return int(response)
        except ValueError:
            pass

        numbers = re.findall(r'\d+', response)
        if numbers:
            return int(numbers[-1])

        return 0

    def get_waypoint_for_instance(self, instance: ObjectInstance) -> Waypoint:
        """Get waypoint coordinates for a specific object instance."""
        return Waypoint(
            x=instance.centroid[0],
            y=instance.centroid[1],
            z=instance.centroid[2]
        )

    def _remove_instance_from_map(self, category: str, instance: ObjectInstance) -> None:
        """Remove a specific instance from the object map."""
        category_lower = category.lower()
        if category_lower in self.object_map:
            self.object_map[category_lower] = [
                inst for inst in self.object_map[category_lower]
                if inst.index != instance.index
            ]
            # Remove category if empty
            if not self.object_map[category_lower]:
                del self.object_map[category_lower]
                # ic(f"Category '{category}' is now empty, removed from map")

    def _select_category(self) -> Optional[str]:
        """Select an object category using LLM or directly if only one available."""
        categories = list(self.object_map.keys())
        if not categories:
            return None

        if len(categories) == 1:
            return categories[0]

        prompt = self._build_category_selection_prompt()
        response = self.llm(prompt)
        selected_idx = self._parse_llm_response(response)
        selected_idx = max(0, min(selected_idx, len(categories) - 1))
        return categories[selected_idx]

    def _select_instance(self, category: str) -> Optional[ObjectInstance]:
        """Select a specific instance from a category using LLM or directly if only one."""
        instances = self.object_map.get(category.lower(), [])
        if not instances:
            return None

        if len(instances) == 1:
            return instances[0]

        prompt = self._build_instance_selection_prompt(category)
        response = self.llm(prompt)
        selected_idx = self._parse_llm_response(response)
        selected_idx = max(0, min(selected_idx, len(instances) - 1))
        return instances[selected_idx]

    def step(self) -> Tuple[bool, Dict]:
        """
        Execute one step of the navigation task.

        Uses two-stage LLM selection:
        1. Select object category based on goal description
        2. Select specific instance based on confidence and position

        On failure, retries with next instance in same category,
        or selects new category if current one is exhausted.

        Returns:
            Tuple of (success: bool, info_dict: dict)
        """
        selected_category = None

        while True:
            # Check time limit before each attempt
            if self._get_remaining_time() <= self.time_buffer:
                return False, {
                    'camera_topic_name': '',
                    'llm_filter_class_name': self.goal_category,
                    'stop_reason': 'timeout',
                    'waypoint': None,
                    'instance_index': None,
                    'is_direct_detection': False,
                    'proxy_object': None,
                }

            # Check if object map is empty
            if not self.object_map:
                return False, {
                    'camera_topic_name': '',
                    'llm_filter_class_name': self.goal_category,
                    'stop_reason': 'failure',
                    'reason': 'No objects available in object map',
                    'waypoint': None,
                    'instance_index': None,
                    'is_direct_detection': False,
                    'proxy_object': None,
                }

            # Stage 1: Select category (only if we don't have one or it's empty)
            if selected_category is None or selected_category.lower() not in self.object_map:
                selected_category = self._select_category()
                if selected_category is None:
                    return False, {
                        'camera_topic_name': '',
                        'llm_filter_class_name': self.goal_category,
                        'stop_reason': 'failure',
                        'reason': 'No categories available',
                        'waypoint': None,
                        'instance_index': None,
                        'is_direct_detection': False,
                        'proxy_object': None,
                    }
                self._selected_category = selected_category
                # ic(f"Selected category: {selected_category}")

            # Stage 2: Select instance from current category
            instance = self._select_instance(selected_category)
            if instance is None:
                # Category is empty, need to select a new one
                # ic(f"No instances left in category '{selected_category}', selecting new category")
                selected_category = None
                continue

            self._selected_instances = self.object_map.get(selected_category.lower(), [])
            waypoint = self.get_waypoint_for_instance(instance)
            # ic(f"Selected instance {instance.index} at {instance.centroid}, confidence {instance.confidence:.2f}")

            # Determine if this is a direct detection or proxy
            goal_lower = self.goal_category.lower()
            is_direct = selected_category.lower() == goal_lower

            # Try to navigate to waypoint
            result, nav_info = self._walk_to_waypoint(waypoint)

            if result:
                # Success - reached the waypoint
                # TODO(NAV): Need nav2 call to actually move to waypoint and get feedback
                return True, {
                    'camera_topic_name': f'/{self.sim_type}/camera/rgb',
                    'llm_filter_class_name': self.goal_category,
                    'stop_reason': 'success',
                    'waypoint': waypoint.to_dict(),
                    'instance_index': instance.index,
                    'is_direct_detection': is_direct,
                    'proxy_object': None if is_direct else selected_category,
                    'confidence': instance.confidence,
                    'goal_description': self.goal_description,
                    'goal_category': self.goal_category,
                    'selected_category': selected_category,
                }
            else:
                stop_reason = nav_info.get('stop_reason', 'other')

                if stop_reason == 'failure':
                    # Navigation failed - remove this instance and try next
                    ic(f"Failed to reach instance {instance.index}, removing from map and retrying")
                    self._remove_instance_from_map(selected_category, instance)
                    # Continue loop to try next instance or new category
                    continue
                else:
                    # timeout/crash/other - return to top level agent
                    return False, {
                        'camera_topic_name': f'/{self.sim_type}/camera/rgb',
                        'llm_filter_class_name': self.goal_category,
                        'stop_reason': stop_reason,
                        'waypoint': waypoint.to_dict(),
                        'instance_index': instance.index,
                        'is_direct_detection': is_direct,
                        'proxy_object': None if is_direct else selected_category,
                    }

# Example usage
if __name__ == "__main__":
    # Create agent with task info in __init__
    agent = WaypointAgent(
        object_map_path="/ssd2/kevin/projects/multi-object-planning/dets.json",
        sim_type="habitat",
        goal_description="a big red bed",
        goal_category="bed",
        task_description="Find the bed in the bedroom",
        current_goal_idx=0,
        current_task_timestamp=time.time(),
        remaining_time=300.0
    )

    # Execute step
    success, info = agent.step()

    print(f"Success: {success}")
    print(f"Info: {info}")
