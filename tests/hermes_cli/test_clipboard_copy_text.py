"""Clipboard transport for transcripts: native write with read-back, OSC 52 inside a byte cap."""

import base64
import subprocess
from unittest.mock import patch

import pytest

from hermes_cli import clipboard as clip


def _completed(stdout="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def test_native_write_is_confirmed_by_reading_the_clipboard_back():
    with patch.object(clip, "write_clipboard_text", return_value=True), \
         patch.object(clip, "read_clipboard_text", return_value="hello"):
        route = clip.copy_text("hello", write_osc52=lambda _: pytest.fail("OSC 52 used"))

    assert (route.route, route.verified) == ("native", True)


def test_a_different_readback_is_reported_unconfirmed():
    with patch.object(clip, "write_clipboard_text", return_value=True), \
         patch.object(clip, "read_clipboard_text", return_value="something else"):
        route = clip.copy_text("hello")

    assert (route.route, route.verified) == ("native", False)


def test_no_readback_backend_means_unconfirmed_not_failed():
    with patch.object(clip, "write_clipboard_text", return_value=True), \
         patch.object(clip, "read_clipboard_text", return_value=None):
        route = clip.copy_text("hello")

    assert (route.route, route.verified) == ("native", False)


def test_native_failure_falls_back_to_osc52_under_the_cap():
    sent = []
    with patch.object(clip, "write_clipboard_text", return_value=False):
        route = clip.copy_text("hello", write_osc52=sent.append)

    assert route.route == "osc52"
    assert route.verified is False  # OSC 52 has no acknowledgement
    assert sent == ["hello"]


def test_oversized_payload_never_reaches_osc52():
    sent = []
    text = "x" * 40_000
    with patch.object(clip, "write_clipboard_text", return_value=False):
        route = clip.copy_text(text, write_osc52=sent.append)

    assert route.route == "file"
    assert sent == []


def test_the_cap_counts_base64_bytes():
    fits = "x" * 24_000  # 32,000 base64 bytes
    assert len(base64.b64encode(fits.encode())) <= clip.OSC52_MAX_BYTES
    sent = []
    with patch.object(clip, "write_clipboard_text", return_value=False):
        assert clip.copy_text(fits, write_osc52=sent.append).route == "osc52"
        assert clip.copy_text("x" * 24_600, write_osc52=sent.append).route == "file"


def test_ssh_prefers_osc52_and_never_touches_the_remote_clipboard():
    with patch.object(clip, "write_clipboard_text", return_value=True) as native, \
         patch.object(clip, "read_clipboard_text", return_value="hello"):
        route = clip.copy_text("hello", prefer_osc52=True, write_osc52=lambda _: None)

    assert route.route == "osc52"
    native.assert_not_called()


def test_large_local_payload_stays_on_the_native_path():
    sent = []
    text = "x" * 200_000
    with patch.object(clip, "write_clipboard_text", return_value=True), \
         patch.object(clip, "read_clipboard_text", return_value=text):
        route = clip.copy_text(text, write_osc52=sent.append)

    assert (route.route, route.verified) == ("native", True)
    assert sent == []


@pytest.mark.platforms("macos")
def test_readback_uses_pbpaste_on_macos():
    with patch.object(clip.sys, "platform", "darwin"), \
         patch.object(clip.shutil, "which", return_value="/usr/bin/pbpaste"), \
         patch.object(clip.subprocess, "run", return_value=_completed("pasted")) as run:
        assert clip.read_clipboard_text() == "pasted"
    assert run.call_args[0][0] == ["pbpaste"]


def test_missing_readback_tool_is_not_an_error():
    with patch.object(clip.sys, "platform", "darwin"), \
         patch.object(clip.shutil, "which", return_value=None):
        assert clip.read_clipboard_text() is None
