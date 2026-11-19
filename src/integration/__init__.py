"""
DIP-CN Integration Package.
State machine, dynamic model registry, and secure network hand-off.
"""

from src.integration.state_machine import (
    TransmissionState,
    IllegalStateTransitionError,
    HandoffStateMachine,
    ALLOWED_TRANSITIONS
)
from src.integration.model_registry import ModelRegistry
from src.integration.handoff import SecureDIPHandoffController

__all__ = [
    "TransmissionState",
    "IllegalStateTransitionError",
    "HandoffStateMachine",
    "ALLOWED_TRANSITIONS",
    "ModelRegistry",
    "SecureDIPHandoffController",
]
