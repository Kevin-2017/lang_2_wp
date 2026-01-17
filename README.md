# lang_2_wp (Language to Waypoint)

A package for converting natural language goal descriptions into navigation waypoints using LLM-based reasoning.

## What It Does

`lang_2_wp` bridges the gap between natural language task descriptions and robot navigation by:

1. **Loading an Object Map**: Reads a pre-built object detection map (`dets.json`) containing detected objects with their 3D centroid positions and detection confidence scores.

2. **Two-Stage LLM Selection**: Uses a Language Model to intelligently select:
   - **Stage 1 (Category Selection)**: Which object category to navigate to based on the goal description
   - **Stage 2 (Instance Selection)**: Which specific instance of that category to visit (based on confidence and position)

3. **Waypoint Generation**: Converts the selected object instance into a ROS-compatible waypoint for navigation.

4. **Retry Logic**: If navigation to a waypoint fails, automatically tries the next instance or selects a new category.

## Installation

```bash
# Install in development mode
pip install -e .

# With optional logging support
pip install -e ".[logging]"
```

## Prerequisites

Start the vLLM server before using the package:

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype auto \
    --max-model-len 8192 \
    --max-num-seqs 2 \
    --gpu-memory-utilization 0.65
```

## Quick Start

```python
import time
from lang_2_wp import WaypointAgent, LLM

# Create the agent
agent = WaypointAgent(
    object_map_path="path/to/dets.json",
    sim_type="habitat",  # or "isaac"
    goal_description="a big red bed",
    goal_category="bed",
    task_description="Find the bed in the bedroom",
    current_goal_idx=0,
    current_task_timestamp=time.time(),
    remaining_time=300.0,  # seconds
)

# Execute navigation step
success, info = agent.step()

print(f"Success: {success}")
print(f"Waypoint: {info['waypoint']}")
print(f"Selected category: {info['selected_category']}")
```

## TODO Methods (To Be Implemented)

The following methods have placeholder implementations and need to be connected to your navigation stack:

| Method | Location | Description |
|--------|----------|-------------|
| `_get_current_position()` | `waypoint_agent.py:122` | Get actual robot position from simulator. Currently returns `(0, 0, 0)`. |
| `_walk_to_waypoint()` | `waypoint_agent.py:128` | Send navigation command to nav2 to move robot to waypoint. Currently returns dummy success. |
| `_reset_nav2()` | `waypoint_agent.py:147` | Reset the nav2 navigation stack. Currently logs and returns `True`. |

### Implementation Notes

```python
def _get_current_position(self) -> Tuple[float, float, float]:
    """
    TODO(NAV): Replace with actual position query from simulator.

    For Habitat: Use habitat_sim.agent.get_state().position
    For Isaac: Use appropriate Isaac Sim API
    """
    return (0.0, 0.0, 0.0)  # Default

def _walk_to_waypoint(self, waypoint: Waypoint) -> Tuple[bool, Dict]:
    """
    TODO(NAV): Replace with nav2 goal action.

    Expected return:
    - (True, info_dict) if waypoint reached successfully
    - (False, {'stop_reason': 'failure'}) if navigation failed
    - (False, {'stop_reason': 'timeout'}) if navigation timed out
    """
    pass

def _reset_nav2(self) -> bool:
    """
    TODO(NAV): Cancel ongoing navigation and reset nav2 state.
    """
    pass
```

## Pipeline Flowchart

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              INITIALIZATION                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  WaypointAgent.__init__()                                                   │
│  ├── Load object_map from dets.json                                         │
│  ├── Store task info (goal_description, goal_category, etc.)                │
│  └── Initialize LLM connection                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              step() MAIN LOOP                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  CHECK TIME REMAINING                                                │   │
│  │  └── If remaining_time <= time_buffer → Return (False, 'timeout')   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  CHECK OBJECT MAP                                                    │   │
│  │  └── If empty → Return (False, 'failure')                           │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  STAGE 1: SELECT CATEGORY                                            │   │
│  │  ├── If only 1 category → Select directly                           │   │
│  │  └── If multiple categories:                                         │   │
│  │      ├── Build category selection prompt                             │   │
│  │      ├── Call LLM with available categories                          │   │
│  │      └── Parse response to get category index                        │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  STAGE 2: SELECT INSTANCE                                            │   │
│  │  ├── If only 1 instance → Select directly                           │   │
│  │  └── If multiple instances:                                          │   │
│  │      ├── Build instance selection prompt (with confidence/position) │   │
│  │      ├── Call LLM with instance details                              │   │
│  │      └── Parse response to get instance index                        │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  GENERATE WAYPOINT                                                   │   │
│  │  └── Convert instance centroid to Waypoint(x, y, z, orientation)    │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  NAVIGATE TO WAYPOINT                                                │   │
│  │  └── Call _walk_to_waypoint() [TODO: nav2 integration]              │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                      │                                      │
│                          ┌───────────┴───────────┐                          │
│                          ▼                       ▼                          │
│  ┌────────────────────────────┐  ┌────────────────────────────────────┐    │
│  │  SUCCESS                   │  │  FAILURE                           │    │
│  │  └── Return (True, info)   │  │  ├── stop_reason == 'failure':    │    │
│  │      with waypoint,        │  │  │   ├── Remove instance from map │    │
│  │      instance_index,       │  │  │   └── RETRY (loop back) ──────┐│    │
│  │      confidence, etc.      │  │  └── stop_reason == 'timeout/    ││    │
│  └────────────────────────────┘  │      crash/other':                ││    │
│                                  │      └── Return (False, info)     ││    │
│                                  └───────────────────────────────────┘│    │
│                                      ▲                                │    │
│                                      └────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              RETRY LOGIC                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  When navigation fails:                                                      │
│  1. Remove failed instance from object_map                                   │
│  2. If category still has instances → Try next instance (Stage 2)           │
│  3. If category is empty → Remove category, select new one (Stage 1)        │
│  4. If all categories exhausted → Return (False, 'failure')                 │
│  5. If time runs out → Return (False, 'timeout')                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Object Map Format

The `dets.json` file should contain an array of detected objects:

```json
[
    {
        "object_name": "bed",
        "confidence": 0.91,
        "centroid": {"x": 6.70, "y": -7.31, "z": -0.01}
    },
    {
        "object_name": "chair",
        "confidence": 0.87,
        "centroid": {"x": 5.47, "y": -1.10, "z": 0.37}
    }
]
```

## Return Values

The `step()` method returns `Tuple[bool, Dict]`:

```python
success, info = agent.step()

# info dictionary contains:
{
    'camera_topic_name': '/habitat/camera/rgb',
    'llm_filter_class_name': 'bed',
    'stop_reason': 'success' | 'failure' | 'timeout' | 'crash' | 'other',
    'waypoint': {'position': {'x': ..., 'y': ..., 'z': ...},
                 'orientation': {'x': 0, 'y': 0, 'z': 0, 'w': 1}},
    'instance_index': 15,
    'is_direct_detection': True,  # False if using proxy object
    'proxy_object': None,         # e.g., 'sink' if looking for 'toothbrush'
    'confidence': 0.91,
    'goal_description': 'a big red bed',
    'goal_category': 'bed',
    'selected_category': 'bed',
}
```

## Classes

| Class | Description |
|-------|-------------|
| `WaypointAgent` | Main agent for language-to-waypoint conversion |
| `BaseNavAgent` | Abstract base class defining the navigation interface |
| `ObjectInstance` | Dataclass representing a detected object |
| `Waypoint` | Dataclass for ROS-compatible waypoint format |
| `LLM` | Text-only language model client |
| `VLM` | Vision-language model client (for image + text) |

## License

MIT
