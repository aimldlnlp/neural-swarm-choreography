from hive import cli


def test_missing_optional_tools_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert "not on PATH" in cli._ffmpeg()["libx264"]
    assert cli._font(str(tmp_path / "missing.otf"))["metadata_verified"] is False


def test_encoder_detection(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "ffmpeg")
    class Result:
        stdout = " V....D libx264 H.264 encoder\n"
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: Result())
    assert cli._ffmpeg()["libx264"] is True


def test_font_metadata_identifies_latin_modern_10(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    font = tmp_path / "font.otf"
    font.touch()
    class FakeFont:
        def getname(self):
            return "Latin Modern Roman", "10 Regular"
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(ImageFont=SimpleNamespace(truetype=lambda *args: FakeFont())))
    assert cli._font(str(font))["metadata_verified"] is True
