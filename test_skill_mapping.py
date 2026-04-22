#!/usr/bin/env python3
"""
Test script to sequentially execute all skills in the controller's skill mapping.
Excludes 'sit down' command. Requires user supervision/approval before each execution.
"""

import time
import sys
from unitree_controller import UnitreeController


def test_skill_mapping(network_interface: str = "enp134s0"):
    """
    Test all skills in the mapping with user supervision.

    Args:
        network_interface: Network interface for Unitree SDK
    """
    try:
        controller = UnitreeController(network_interface=network_interface)
    except Exception as e:
        print(f"Failed to initialize controller: {e}")
        sys.exit(1)

    # Get all skills except 'sit down'
    skills_to_test = [
        skill for skill in controller.SKILL_MAP.keys()
        if skill != "sit down"
    ]

    print("\n" + "="*60)
    print("SKILL MAPPING TEST - ROBOT SUPERVISION MODE")
    print("="*60)
    print(f"\nRobot initialized to state: {controller.get_state().value}")
    print(f"\nSkills to test ({len(skills_to_test)}):")
    for i, skill in enumerate(skills_to_test, 1):
        print(f"  {i}. {skill}")

    print("\n" + "="*60)
    print("PRESS ENTER TO START TESTING")
    print("="*60)
    input()

    # Execute each skill with user confirmation
    for i, skill_name in enumerate(skills_to_test, 1):
        print(f"\n[{i}/{len(skills_to_test)}] Next skill: {skill_name}")
        print(f"     Current robot state: {controller.get_state().value}")
        print("\n  Options:")
        print("    [ENTER] - Execute skill")
        print("    [s]     - Skip skill")
        print("    [q]     - Quit testing")

        user_input = input("\n  > ").strip().lower()

        if user_input == "q":
            print("\nQuitting test sequence...")
            break
        elif user_input == "s":
            print(f"  Skipped: {skill_name}")
            continue

        # Execute the skill
        print(f"\n  >>> Executing: {skill_name}")
        success = controller.execute_skill(skill_name)

        if success:
            print(f"  ✓ Executed successfully")
        else:
            print(f"  ✗ Execution failed or skipped")

        # Brief delay before next skill
        time.sleep(1.0)

    # Final cleanup
    print("\n" + "="*60)
    print("TEST COMPLETE - SHUTTING DOWN")
    print("="*60)
    try:
        controller.shutdown()
        print("Shutdown successful")
    except Exception as e:
        print(f"Shutdown error: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        interface = "enp134s0"
        print(f"No interface provided, using default: {interface}")
    else:
        interface = sys.argv[1]

    print("\nWARNING: Ensure robot has clear space and is under supervision!")
    input("Press Enter to continue...")

    test_skill_mapping(network_interface=interface)
