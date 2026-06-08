"""State snapshot injector.

Before every request we inject the current goal + task + progress into a
system message. If a provider dies mid-task and LiteLLM falls over to the
next provider, the new model already has the full snapshot in its context
so work continues without re-introduction.
"""

from typing import List


def build_snapshot_prompt(session: dict) -> str:
    """Build a compact context prefix from the session dict.

    Returns an empty string when there is nothing useful to inject.
    """
    if not session:
        return ""

    parts: List[str] = ["[SESSION CONTEXT]"]

    if session.get("goal"):
        parts.append(f"Goal: {session['goal']}")
    if session.get("current_task"):
        parts.append(f"Current task: {session['current_task']}")
    if session.get("last_action"):
        parts.append(f"Last action: {session['last_action']}")
    if session.get("modified_files"):
        files = ", ".join(session["modified_files"][:5])  # cap at 5
        parts.append(f"Modified files: {files}")
    if session.get("next_step"):
        parts.append(f"Next expected step: {session['next_step']}")

    # Only one informational header so far -> no real state to inject.
    if len(parts) == 1:
        return ""

    parts.append("[Continue from this state. Do not re-introduce yourself.]")
    return "\n".join(parts)


def inject_snapshot(messages: list, session: dict) -> list:
    """Prepend snapshot as a system message if session has state.

    If a system message already exists at index 0, the snapshot is merged
    into it; otherwise a new system message is inserted at the front.
    """
    snapshot = build_snapshot_prompt(session)
    if not snapshot:
        return messages

    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = snapshot + "\n\n" + messages[0]["content"]
    else:
        messages.insert(0, {"role": "system", "content": snapshot})

    return messages
