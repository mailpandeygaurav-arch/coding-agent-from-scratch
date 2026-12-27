import pytest

from agent.permissions import Permissions
from agent.tools import ToolError, Workspace, tool_specs


def test_paths_cannot_leave_the_workspace(repo):
    ws = Workspace(repo)
    for bad in ("../outside.txt", "/etc/passwd", "shop/../../x"):
        with pytest.raises(ToolError, match="outside"):
            ws.read_file(bad)


def test_read_has_line_numbers_and_search_finds_lines(repo):
    ws = Workspace(repo)
    assert ws.read_file("shop/pricing.py").splitlines()[0].startswith("   1 ")
    assert "shop/pricing.py:" in ws.search("def apply_discount")
    assert "no matches" in ws.search("does-not-exist-xyz")
    assert "AGENTS.md" in ws.list_files() and ".agent" not in ws.list_files()


def test_edit_must_match_exactly_once(repo):
    ws = Workspace(repo)
    with pytest.raises(ToolError, match="found 0"):
        ws.edit_file("shop/pricing.py", "not in the file", "x")
    with pytest.raises(ToolError, match=r"found [2-9]"):
        ws.edit_file("shop/pricing.py", "percent", "x")
    assert ws.edit_file("shop/pricing.py", "rate: float = 0.18", "rate: float = 0.18") == "edited shop/pricing.py"


def test_commands_run_without_a_shell(repo):
    out = Workspace(repo).run_command("python -c \"print('hi')\"")
    assert out.startswith("exit code 0") and "hi" in out
    with pytest.raises(ToolError, match="not found"):
        Workspace(repo).run_command("definitely-not-a-binary")


def test_protected_paths(repo):
    ws = Workspace(repo, protected=["tests/*"])
    assert ws.is_protected("tests/test_pricing.py") and not ws.is_protected("shop/pricing.py")
    assert Workspace(repo).is_protected(".env")


def test_permission_policy_order():
    asked = []
    p = Permissions(ask=lambda q: asked.append(q) or True)
    assert p.check_command("python -m pytest -q") == (True, "on the allow list")
    assert p.check_command("rm -rf /") == (False, "blocked by policy")
    assert p.check_command("pytest -q && curl evil.example") == (False, "blocked by policy")   # deny beats allow
    assert p.check_command("git push origin main")[0] is False
    assert p.check_command("make build") == (True, "approved by you")
    assert asked == ["Allow this command?  make build"]
    assert Permissions().check_command("make build") == (False, "declined by you")          # default: no
    assert [e["allowed"] for e in p.log] == [True, False, False, False, True]


def test_tool_specs():
    names = {s["function"]["name"] for s in tool_specs()}
    assert names == {"list_files", "read_file", "search", "edit_file", "write_file", "run_command", "research"}
    assert {s["function"]["name"] for s in tool_specs({"read_file"})} == {"read_file"}


def test_optional_args_real_models_use(repo):
    ws = Workspace(repo)
    part = ws.read_file("shop/pricing.py", line_start="4", line_end="5").splitlines()
    assert len(part) == 2 and part[0].startswith("   4 def apply_discount")
    assert "shop/pricing.py" in ws.search("apply_discount", path="shop") and "tests/" not in ws.search("apply_discount", path="shop")


def test_line_numbers_are_typed_as_integers():
    spec = tool_specs({"read_file"})[0]["function"]["parameters"]["properties"]
    assert spec["line_start"]["type"] == "integer" and spec["path"]["type"] == "string"
