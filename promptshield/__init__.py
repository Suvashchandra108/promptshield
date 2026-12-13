"""PromptShield: fast, explainable prompt-injection and jailbreak detection."""

from .guard import Guard, Verdict

__all__ = ["Guard", "Verdict"]
__version__ = "1.0.0"
