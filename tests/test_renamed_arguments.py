"""Renamed policy and formatter arguments: the old names keep working, with a
DeprecationWarning, until they are removed."""

import pytest

from chat_bricks.policies import (JsonFormatter, JsonIndentedFormatter, JsonMinifiedFormatter,
                                  SkillPolicy)

TOOLS = [{"name": "a", "x": 1}, {"name": "b", "x": 2}]


def test_skill_policy_joiner_is_separator():
    with pytest.warns(DeprecationWarning, match="SkillPolicy.joiner is renamed to separator"):
        policy = SkillPolicy(joiner=" | ")
    assert policy.separator == " | "
    assert policy.format_skills([{"name": "a", "description": "A"}, {"name": "b", "description": "B"}]) == (
        "- a: A | - b: B"
    )
    with pytest.warns(DeprecationWarning):
        assert policy.joiner == " | "
    with pytest.warns(DeprecationWarning):
        policy.joiner = ";"
    assert policy.separator == ";"


def test_skill_policy_new_name_does_not_warn(recwarn):
    assert SkillPolicy(separator=" | ").separator == " | "
    assert SkillPolicy().separator == "\n"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_json_formatter_old_names():
    with pytest.warns(DeprecationWarning, match="JsonFormatter.separators is renamed to json_separators"):
        old = JsonFormatter(separators=(",", ":"), tool_separator="\n")
    new = JsonFormatter(json_separators=(",", ":"), tool_separator="\n")
    assert old.format(TOOLS) == new.format(TOOLS) == '{"name":"a","x":1}\n{"name":"b","x":2}'
    with pytest.warns(DeprecationWarning, match="JsonFormatter.joiner is renamed to tool_separator"):
        assert JsonFormatter(joiner=" ; ").tool_separator == " ; "
    with pytest.warns(DeprecationWarning):
        assert new.separators == (",", ":")
    with pytest.warns(DeprecationWarning):
        assert new.joiner == "\n"


def test_json_formatter_defaults_unchanged(recwarn):
    formatter = JsonFormatter()
    assert formatter.json_separators is None and formatter.tool_separator == "\n"
    assert JsonMinifiedFormatter().tool_separator == "\n"
    assert JsonIndentedFormatter().tool_separator == "\n\n"
    assert JsonMinifiedFormatter("\n\n").tool_separator == "\n\n"  # positional, as before
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize("cls", [JsonMinifiedFormatter, JsonIndentedFormatter])
def test_subclass_joiner_still_works(cls):
    with pytest.warns(DeprecationWarning, match=f"{cls.__name__}.joiner is renamed to tool_separator"):
        assert cls(joiner="|").tool_separator == "|"


def test_old_and_new_name_together_raise():
    with pytest.raises(TypeError, match="pass 'tool_separator' only"):
        JsonFormatter(joiner="|", tool_separator="|")
    with pytest.raises(TypeError, match="pass 'json_separators' only"):
        JsonFormatter(separators=(",", ":"), json_separators=(",", ":"))


def test_warning_points_at_the_caller():
    with pytest.warns(DeprecationWarning) as record:
        JsonFormatter(joiner="|")
        SkillPolicy(joiner="|")
    assert all(w.filename == __file__ for w in record)
