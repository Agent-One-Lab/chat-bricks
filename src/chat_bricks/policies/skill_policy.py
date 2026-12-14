"""Skill rendering policy.

Mirrors :class:`ToolPolicy` but is intentionally minimal: a skill is just a
``name`` + ``description`` per the skill spec, so the policy only needs a
single per-skill template and a separator. Skills always live in the
system message — there is no equivalent of ``ToolPlacement``.
"""

import dataclasses
from typing import Any, Callable, Dict, List, Mapping

from ._deprecation import _UNSET, renamed, renamed_property


def _coerce_skill(skill: Any) -> Dict[str, Any]:
    """Accept dicts or objects exposing ``name``/``description`` attributes."""
    if isinstance(skill, Mapping):
        return dict(skill)
    name = getattr(skill, "name", None)
    description = getattr(skill, "description", "")
    if name is None:
        raise TypeError(
            f"skill entries must be dicts or have a .name attribute, got {type(skill).__name__}"
        )
    return {"name": name, "description": description}


@dataclasses.dataclass(init=False)
class SkillPolicy:
    """How a list of skills becomes the inner text of the ``{skills}`` placeholder.

    Args:
        single_skill_template: The text for one skill, with ``{name}`` and
            ``{description}``.
        separator: Text between skills.
        content_processor: Optional callable applied to each skill dict first.
        joiner: Deprecated name of ``separator``.
    """

    single_skill_template: str = "- {name}: {description}"
    separator: str = "\n"
    content_processor: Callable[[Dict], Dict] = None

    def __init__(
        self,
        single_skill_template: str = "- {name}: {description}",
        separator: str = _UNSET,
        content_processor: Callable[[Dict], Dict] = None,
        *,
        joiner=_UNSET,
    ):
        self.single_skill_template = single_skill_template
        self.separator = renamed("SkillPolicy", "joiner", "separator", joiner, separator, "\n")
        self.content_processor = content_processor

    def format_skill(self, skill: Any) -> str:
        skill_dict = _coerce_skill(skill)
        if self.content_processor is not None:
            skill_dict = self.content_processor(skill_dict)
        return self.single_skill_template.format(**skill_dict)

    def format_skills(self, skills: List[Any]) -> str:
        return self.separator.join(self.format_skill(s) for s in skills)


SkillPolicy.joiner = renamed_property("SkillPolicy", "joiner", "separator")
