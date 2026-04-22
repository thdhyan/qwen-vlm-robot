#!/usr/bin/env python3
"""
Unitree G1 robot controller with state machine for skill execution.
Maps predicted skills to G1 arm and locomotion actions.
"""

import time
import sys
from enum import Enum
from dataclasses import dataclass

try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    HAS_UNITREE_SDK = True
except ImportError as e:
    print(f"Warning: {e}")
    HAS_UNITREE_SDK = False


class RobotState(Enum):
    """Robot postural state."""
    STANDING = "standing"
    SITTING = "sitting"
    UNKNOWN = "unknown"


@dataclass
class SkillConfig:
    """Configuration for a skill execution."""
    name: str
    state_type: str  # "locomotion" or "arm"
    target_state: RobotState = None  # For locomotion skills
    arm_action: str = None  # For arm skills (key in action_map)
    needs_release: bool = False  # If True, auto-release after sleep


class UnitreeController:
    """
    G1 robot controller with state machine.
    Tracks robot state and executes skills safely.
    """

    # Skill definitions
    SKILL_MAP = {
        "standing still": SkillConfig(
            name="standing still",
            state_type="locomotion",
            target_state=RobotState.STANDING,
        ),
        "stand up": SkillConfig(
            name="stand up",
            state_type="locomotion",
            target_state=RobotState.STANDING,
        ),
        "shake hand": SkillConfig(
            name="shake hand",
            state_type="arm",
            arm_action="shake hand",
            needs_release=True,
        ),
        "face wave": SkillConfig(
            name="face wave",
            state_type="arm",
            arm_action="face wave",
            needs_release=False,
        ),
        "high wave": SkillConfig(
            name="high wave",
            state_type="arm",
            arm_action="high wave",
            needs_release=False,
        ),
        "heart": SkillConfig(
            name="heart",
            state_type="arm",
            arm_action="heart",
            needs_release=True,
        ),
        "two-hand kiss": SkillConfig(
            name="two-hand kiss",
            state_type="arm",
            arm_action="two-hand kiss",
            needs_release=False,
        ),
        "single arm flex": SkillConfig(
            name="single arm flex",
            state_type="arm",
            arm_action="right hand up",
            needs_release=True,
        ),
    }

    def __init__(self, network_interface: str = "enp134s0"):
        """
        Initialize Unitree controller.

        Args:
            network_interface: Network interface for Unitree SDK (default: enp134s0)
        """
        if not HAS_UNITREE_SDK:
            raise ImportError("unitree_sdk2py not available")

        self.network_interface = network_interface
        self.state = RobotState.UNKNOWN
        self.arm_client = None
        self.loco_client = None
        self.last_execution_time = 0.0
        self.execution_cooldown = 2.0  # seconds

        self._initialize()

    def _initialize(self):
        """Initialize SDK and clients."""
        print(f"[UnitreeController] Initializing with interface: {self.network_interface}")

        try:
            ChannelFactoryInitialize(0, self.network_interface)
            print("[UnitreeController] Channel initialized")
        except Exception as e:
            print(f"[UnitreeController] Channel init failed: {e}")
            raise

        # Initialize arm action client
        try:
            self.arm_client = G1ArmActionClient()
            self.arm_client.SetTimeout(10.0)
            self.arm_client.Init()
            print("[UnitreeController] Arm client ready")
        except Exception as e:
            print(f"[UnitreeController] Arm client init failed: {e}")
            raise

        # Initialize locomotion client
        try:
            self.loco_client = LocoClient()
            self.loco_client.SetTimeout(10.0)
            self.loco_client.Init()
            print("[UnitreeController] Loco client ready")
        except Exception as e:
            print(f"[UnitreeController] Loco client init failed: {e}")
            raise

        # Initialize to standing
        self.state = RobotState.STANDING
        print("[UnitreeController] Initialized to STANDING state")

    def execute_skill(self, skill_name: str) -> bool:
        """
        Execute a skill with state machine safety checks.

        Args:
            skill_name: Skill name from skills.txt

        Returns:
            True if executed, False if skipped (cooldown/invalid)
        """
        now = time.monotonic()
        if now - self.last_execution_time < self.execution_cooldown:
            print(f"[Skill] {skill_name} - cooldown active ({self.execution_cooldown}s)")
            return False

        if skill_name not in self.SKILL_MAP:
            print(f"[Skill] {skill_name} - unknown skill")
            return False

        config = self.SKILL_MAP[skill_name]

        try:
            if config.state_type == "locomotion":
                return self._execute_locomotion(skill_name, config)
            elif config.state_type == "arm":
                return self._execute_arm_skill(skill_name, config)
        except Exception as e:
            print(f"[Skill] {skill_name} - execution error: {e}")
            return False
        finally:
            self.last_execution_time = now

        return False

    def _execute_locomotion(self, skill_name: str, config: SkillConfig) -> bool:
        """Execute a locomotion skill (state transition)."""
        target_state = config.target_state

        # Check if transition is needed
        if self.state == target_state:
            print(f"[Skill] {skill_name} - already in {target_state.value} state, skipping")
            return False

        print(f"[Skill] {skill_name} - transitioning {self.state.value} → {target_state.value}")

        if target_state == RobotState.STANDING:
            self.loco_client.Squat2StandUp()
            time.sleep(1.0)
        elif target_state == RobotState.SITTING:
            self.loco_client.StandUp2Squat()
            time.sleep(1.0)

        self.state = target_state
        return True

    def _execute_arm_skill(self, skill_name: str, config: SkillConfig) -> bool:
        """Execute an arm skill with state safety checks."""
        # Ensure robot is standing before arm movement
        if self.state != RobotState.STANDING:
            print(f"[Skill] {skill_name} - transitioning to STANDING before arm move")
            self.loco_client.Squat2StandUp()
            time.sleep(1.0)
            self.state = RobotState.STANDING

        # Execute arm action
        action_name = config.arm_action
        try:
            action = action_map.get(action_name)
            if action is None:
                print(f"[Skill] {skill_name} - action '{action_name}' not found in action_map")
                return False

            print(f"[Skill] {skill_name} - executing arm action: {action_name}")
            self.arm_client.ExecuteAction(action)

            # Some actions need sleep + release, others don't
            if config.needs_release:
                time.sleep(2.0)
                print(f"[Skill] {skill_name} - returning to neutral (release)")
                self.arm_client.ExecuteAction(action_map.get("release arm"))
                time.sleep(0.5)

            return True

        except Exception as e:
            print(f"[Skill] {skill_name} - arm execution error: {e}")
            return False

    def get_state(self) -> RobotState:
        """Get current robot state."""
        return self.state

    def shutdown(self):
        """Graceful shutdown — release arm but keep robot locked in standing position."""
        try:
            if self.arm_client:
                self.arm_client.ExecuteAction(action_map.get("release arm"))
            # Do NOT call Damp() — keep robot locked in standing position
            print("[UnitreeController] Shutdown complete — robot locked in standing")
        except Exception as e:
            print(f"[UnitreeController] Shutdown error: {e}")


if __name__ == "__main__":
    # Test the controller
    if len(sys.argv) < 2:
        interface = "enp134s0"
        print(f"No interface provided, using default: {interface}")
    else:
        interface = sys.argv[1]

    try:
        controller = UnitreeController(network_interface=interface)
        print("\nAvailable skills:")
        for skill in controller.SKILL_MAP.keys():
            print(f"  - {skill}")

        # Test a skill
        print("\nTesting 'standing still' skill...")
        controller.execute_skill("standing still")
        time.sleep(2)

        controller.shutdown()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
