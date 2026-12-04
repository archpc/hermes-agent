"""Tests for banner skills display — terminal-width-aware truncation."""

import os
from unittest.mock import patch

from rich.console import Console

from hermes_cli import banner
from tools import schemas as tool_schemas
import tools.mcp.discovery

def _build_banner_with_skills(skills_by_category, term_width=160):
    """Helper: build banner with given skills and return captured output."""
    with (
        patch.object(
            tool_schemas,
            "check_tool_availability",
            return_value=([], []),
        ),
        patch.object(banner, "get_available_skills", return_value=skills_by_category),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(banner, "format_banner_version_label", return_value="test"),
        patch.object(banner, "get_latest_release_tag", return_value=None),
        patch.object(tools.mcp.discovery, "get_mcp_status", return_value=[]),
        patch("shutil.get_terminal_size", return_value=os.terminal_size((term_width, 50))),
    ):
        console = Console(
            record=True, force_terminal=False, color_system=None, width=term_width
        )
        banner.build_welcome_banner(
            console=console,
            model="anthropic/test-model",
            cwd="/tmp/project",
            tools=[],
        )
        return console.export_text()

def test_wide_terminal_counts_skills_without_printing_inventory():
    skills = {"research": [f"skill-{i:02d}" for i in range(15)]}
    text = _build_banner_with_skills(skills, term_width=200)

    assert "15 skills" in text
    assert "skill-08" not in text

def test_minimum_full_banner_width_has_no_overflow():
    from rich.cells import cell_len
    skills = {"security": ["auth", "vault"]}
    text = _build_banner_with_skills(skills, term_width=80)

    assert "2 skills" in text
    assert "vault" not in text
    assert all(cell_len(line) <= 80 for line in text.splitlines())
