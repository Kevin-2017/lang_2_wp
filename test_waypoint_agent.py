"""
Unit test for WaypointAgent

Test scenario:
- Target objects: "a big red bed", "toothbrush", "dining table"
- Ground truth indices in dets.json:
  - a big red bed: should select bed category, then pick an instance
  - toothbrush: NOT IN MAP - should use PROXY (likely near sink)
  - dining table: should select dining table category (only one instance)

This tests:
1. Two-stage LLM selection (category then instance)
2. Direct detection matching (bed, dining table)
3. Proxy location reasoning (toothbrush -> sink)

To run this test:
1. First install the package: pip install -e .
2. Make sure vLLM server is running:
   vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 --host 0.0.0.0 --port 8000 --dtype auto --max-model-len 8192 --max-num-seqs 2 --gpu-memory-utilization 0.65
3. Then run: python test_waypoint_agent.py
"""

import sys
import time
from pathlib import Path

from lang_2_wp import WaypointAgent, ObjectInstance
from lang_2_wp.utils.llm import LLM

# Project root for finding dets.json
project_root = Path(__file__).parent


class PrintingLLM(LLM):
    """
    LLM subclass that prints prompts and responses.

    Connects to the vLLM server running Qwen3-VL-8B-Instruct-FP8.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prompts = []
        self.responses = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)

        # Print LLM prompt
        print("\n" + "-"*60)
        print(f"LLM CALL #{self.call_count + 1}")
        print("-"*60)
        print("PROMPT:")
        print(prompt)
        print("-"*60)

        # Call the parent LLM
        response = super().__call__(prompt)

        self.responses.append(response)

        # Print LLM response
        print("RESPONSE:")
        print(response)
        print("-"*60 + "\n")

        return response


def test_waypoint_agent_step():
    """Test the step() interface with multiple goals."""

    # Test cases
    test_cases = [
        {
            "goal_description": "plastic bottle",
            "goal_category": "unkown",  # unknown category to force proxy reasoning
            "task_description": "Find a plastic bottle in the kitchen",
            "expected_direct": False,  # dining table exists in map
        },
        {
            "goal_description": "a big red bed",
            "goal_category": "bed",
            "task_description": "Find a big red bed in the house",
            "expected_direct": True,  # bed category exists in map
        },
        {
            "goal_description": "toothbrush",
            "goal_category": "toothbrush",
            "task_description": "Find a toothbrush in the bathroom",
            "expected_direct": False,  # toothbrush not in map
        },
        {
            "goal_description": "dining table",
            "goal_category": "dining table",
            "task_description": "Find the dining table",
            "expected_direct": True,  # dining table exists in map
        },
     
    ]

    # Initialize LLM (shared across tests)
    printing_llm = PrintingLLM()
    dets_path = project_root / "dets.json"

    print("\n" + "="*60)
    print("Test: WaypointAgent step() Interface")
    print("="*60)

    results = []

    for idx, test_case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"Test Case {idx + 1}: {test_case['goal_description']}")
        print("="*60)

        # Create a new agent for each task (task info in __init__)
        agent = WaypointAgent(
            object_map_path=str(dets_path),
            sim_type="habitat",
            goal_description=test_case["goal_description"],
            goal_category=test_case["goal_category"],
            task_description=test_case["task_description"],
            current_goal_idx=idx,
            current_task_timestamp=time.time(),
            remaining_time=300.0,
            llm=printing_llm,
        )

        # Execute step
        success, info = agent.step()

        print(f"\nResult:")
        print(f"  Success: {success}")
        print(f"  Stop reason: {info['stop_reason']}")
        print(f"  Selected category: {info.get('selected_category', 'N/A')}")
        print(f"  Instance index: {info['instance_index']}")
        print(f"  Is direct detection: {info['is_direct_detection']}")
        print(f"  Proxy object: {info['proxy_object']}")
        if info['waypoint']:
            wp = info['waypoint']
            print(f"  Waypoint: ({wp['position']['x']:.2f}, {wp['position']['y']:.2f}, {wp['position']['z']:.2f})")
        if 'confidence' in info:
            print(f"  Confidence: {info['confidence']:.2f}")

        results.append({
            "test_case": test_case,
            "success": success,
            "info": info,
        })

    # Verify results
    print("\n" + "="*60)
    print("Results Verification")
    print("="*60)

    all_passed = True

    for r in results:
        test_case = r["test_case"]
        info = r["info"]
        goal_desc = test_case["goal_description"]
        expected_direct = test_case["expected_direct"]

        # Check if waypoint was generated
        if not r["success"]:
            print(f"  {goal_desc}: FAIL (no waypoint generated)")
            all_passed = False
            continue

        # Verify direct vs proxy detection
        if info["is_direct_detection"] == expected_direct:
            status = "PASS"
        else:
            status = "FAIL"
            all_passed = False

        print(f"  {goal_desc}: {status}")
        print(f"    Expected direct: {expected_direct}, Got: {info['is_direct_detection']}")
        print(f"    Selected category: {info.get('selected_category', 'N/A')}")
        print(f"    Proxy object: {info['proxy_object']}")

    print("="*60)
    print(f"Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"LLM calls made: {printing_llm.call_count}")
    print("="*60)

    return all_passed


def test_object_map_loading():
    """Test that the object map loads correctly."""

    printing_llm = PrintingLLM()
    dets_path = project_root / "example_data/dets.json"

    # Create agent with minimal required args
    agent = WaypointAgent(
        object_map_path=str(dets_path),
        sim_type="habitat",
        goal_description="test",
        goal_category="bed",
        task_description="Test",
        current_goal_idx=0,
        current_task_timestamp=time.time(),
        remaining_time=300.0,
        llm=printing_llm,
    )

    print("\n" + "="*60)
    print("Test: Object Map Loading")
    print("="*60)

    # Check that objects were loaded
    assert "bed" in agent.object_map, "bed should be in object map"
    assert "sink" in agent.object_map, "sink should be in object map"
    assert "dining table" in agent.object_map, "dining table should be in object map"
    assert "toothbrush" not in agent.object_map, "toothbrush should NOT be in object map"

    # Check bed instances
    bed_instances = agent.object_map["bed"]
    print(f"  Number of bed instances: {len(bed_instances)}")
    assert len(bed_instances) == 19, f"Expected 19 bed instances, got {len(bed_instances)}"

    # Check that index 15 has highest confidence among beds
    bed_confidences = [(inst.index, inst.confidence) for inst in bed_instances]
    highest_conf_bed = max(bed_confidences, key=lambda x: x[1])
    print(f"  Highest confidence bed: index {highest_conf_bed[0]}, conf {highest_conf_bed[1]:.4f}")
    assert highest_conf_bed[0] == 15, f"Expected bed index 15 to have highest confidence, got {highest_conf_bed[0]}"

    # Check dining table
    dining_table_instances = agent.object_map["dining table"]
    print(f"  Number of dining table instances: {len(dining_table_instances)}")
    assert len(dining_table_instances) == 1, "Expected 1 dining table instance"
    assert dining_table_instances[0].index == 85, "Dining table should be at index 85"

    print("  All object map tests PASSED")
    print("="*60)

    return True


if __name__ == "__main__":
    print("\nRunning WaypointAgent Unit Tests\n")

    # Run tests
    test1_passed = test_object_map_loading()
    test2_passed = test_waypoint_agent_step()

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"  Object Map Loading: {'PASSED' if test1_passed else 'FAILED'}")
    print(f"  step() Interface: {'PASSED' if test2_passed else 'FAILED'}")
    print("="*60)

    if test1_passed and test2_passed:
        print("\nAll tests passed!")
        sys.exit(0)
    else:
        print("\nSome tests failed!")
        sys.exit(1)
