"""Pinned OpenHands loop detection shared by new R3/R4/R5 episodes."""

from dataclasses import dataclass
from types import SimpleNamespace

LOOP_POLICY = "openhands-e644a2ca-native-events-phase-reset-v1"


class LoopDetector:
    def __init__(self, *, api=None):
        if api is None:
            from openhands.controller.stuck import StuckDetector
            from openhands.events.action.action import Action
            from openhands.events.action.commands import CmdRunAction, IPythonRunCellAction
            from openhands.events.observation.error import ErrorObservation
            api = SimpleNamespace(StuckDetector=StuckDetector, Action=Action,
                                  CmdRunAction=CmdRunAction, IPythonRunCellAction=IPythonRunCellAction,
                                  ErrorObservation=ErrorObservation)
        self.api = api
        self.state = SimpleNamespace(history=[], almost_stuck=0)
        self.detector = api.StuckDetector(self.state)

        @dataclass
        class RejectedToolAction(api.Action):
            content: str

        self.rejected_action = RejectedToolAction

    def reset(self):
        self.state.history.clear()
        self.state.almost_stuck = 0

    def record_execution(self, pair):
        if pair is None:
            raise RuntimeError("Native runtime events required for loop detection")
        self.state.history.extend(pair)

    def record_error(self, action, content, error):
        # These errors belong to our role controller, not the native runtime.
        # Preserve the intended tool identity when available; otherwise compare
        # the complete malformed assistant response. Never execute a rejection.
        native = None
        if action is not None:
            try:
                if action.fn == "execute_bash":
                    native = self.api.CmdRunAction(command=action.params["command"])
                    native.timeout = 300
                elif action.fn == "str_replace_editor":
                    import json
                    params = dict(action.params)
                    for field in ("view_range", "insert_line"):
                        if field in params:
                            params[field] = json.loads(params[field])
                    native = self.api.IPythonRunCellAction(
                        code=f"print(file_editor(**{params!r}))", include_extra=False)
            except (KeyError, ValueError, TypeError):
                pass
        if native is None:
            native = self.rejected_action(content=content)
        self.state.history.extend((native, self.api.ErrorObservation(content=str(error))))

    def is_stuck(self):
        return self.detector.is_stuck()
