"""
Transmission and Processing State Machine for DIP-CN Integration.
Enforces the strict lifecycle:
RECEIVED -> VERIFYING -> {
    ACCEPTED -> SENT_TO_DIP -> PROCESSING -> COMPLETED
    REJECTED -> QUARANTINED -> BLOCKED
}
"""

from typing import Dict, Any, List, Optional
from enum import Enum
import time


class TransmissionState(str, Enum):
    """Enumeration of all discrete lifecycle states."""
    RECEIVED = "RECEIVED"
    VERIFYING = "VERIFYING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    SENT_TO_DIP = "SENT_TO_DIP"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    QUARANTINED = "QUARANTINED"
    BLOCKED = "BLOCKED"


class IllegalStateTransitionError(Exception):
    """Raised when an unauthorized state transition is attempted."""
    pass


# Strict directed acyclic transition map
ALLOWED_TRANSITIONS = {
    TransmissionState.RECEIVED: [TransmissionState.VERIFYING],
    TransmissionState.VERIFYING: [TransmissionState.ACCEPTED, TransmissionState.REJECTED],
    TransmissionState.ACCEPTED: [TransmissionState.SENT_TO_DIP],
    TransmissionState.SENT_TO_DIP: [TransmissionState.PROCESSING],
    TransmissionState.PROCESSING: [TransmissionState.COMPLETED, TransmissionState.BLOCKED],
    TransmissionState.REJECTED: [TransmissionState.QUARANTINED],
    TransmissionState.QUARANTINED: [TransmissionState.BLOCKED],
    TransmissionState.COMPLETED: [],  # Terminal state
    TransmissionState.BLOCKED: []     # Terminal state
}


class HandoffStateMachine:
    """
    State machine instance tracking an individual transmission lifecycle.
    """
    def __init__(self, transmission_id: str):
        self.transmission_id = transmission_id
        self.current_state = TransmissionState.RECEIVED
        self.created_at = time.time()
        self.history: List[Dict[str, Any]] = [
            {
                "state": self.current_state.value,
                "timestamp_utc": self.created_at,
                "message": "Transmission received over network socket."
            }
        ]

    def transition_to(self, new_state: TransmissionState, message: str = "") -> TransmissionState:
        """
        Transition state machine to new_state if permitted by ALLOWED_TRANSITIONS.
        Raises IllegalStateTransitionError if transition is invalid.
        """
        valid_next_states = ALLOWED_TRANSITIONS.get(self.current_state, [])
        if new_state not in valid_next_states:
            raise IllegalStateTransitionError(
                f"Illegal state transition for '{self.transmission_id}': "
                f"cannot transition from {self.current_state.value} to {new_state.value}. "
                f"Allowed transitions: {[s.value for s in valid_next_states]}"
            )

        now = time.time()
        self.current_state = new_state
        self.history.append({
            "state": new_state.value,
            "timestamp_utc": now,
            "message": message or f"Transitioned to {new_state.value}"
        })
        return self.current_state

    def is_terminal(self) -> bool:
        """Check if current state is terminal (COMPLETED or BLOCKED)."""
        return self.current_state in [TransmissionState.COMPLETED, TransmissionState.BLOCKED]

    def get_summary(self) -> Dict[str, Any]:
        """Return structured lifecycle telemetry summary."""
        total_time = self.history[-1]["timestamp_utc"] - self.created_at
        return {
            "transmission_id": self.transmission_id,
            "final_state": self.current_state.value,
            "is_terminal": self.is_terminal(),
            "total_lifecycle_seconds": round(total_time, 4),
            "transition_count": len(self.history),
            "state_history": self.history
        }
