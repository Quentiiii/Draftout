"""Supported branching layouts for one Draftout training image."""


def draft_group_size(num_drafts: int, num_continuations_per_draft: int, *, advantage_mode: str = "sae") -> int:
    """Validate the branch counts and return the number of response trajectories."""
    # The flat control has no within-draft degrees of freedom for SAE.
    if advantage_mode == "grpo" and (num_drafts, num_continuations_per_draft) == (4, 1):
        return 4
    if num_drafts != 2:
        raise ValueError("Draft GRPO requires num_drafts=2.")
    if num_continuations_per_draft not in (2, 4):
        raise ValueError("Draft GRPO requires num_continuations_per_draft=2 or 4.")
    return 2 * int(num_continuations_per_draft)
