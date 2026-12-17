from .base import BaseTool, register_tool


@register_tool
class FinishTool(BaseTool):
    """No-op tool dispatched when a trajectory ends."""

    tool_type = "finish"

    def __init__(self, other_tools=None, **kwargs):
        super().__init__(**kwargs)
        self.other_tools = other_tools or {}

    def get_usage_inst(self):
        return "Signals that the trajectory has ended; takes no action."

    def parse_action(self, action):
        return action, True

    def conduct_action(self, trajectory_id, action, extra_field):
        for tool in self.other_tools.values():
            try:
                if hasattr(tool, "has_env") and tool.has_env(trajectory_id):
                    tool.delete_env(trajectory_id)
            except Exception:
                pass
        return "", True, True
