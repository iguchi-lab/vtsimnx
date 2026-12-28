from tools.generate_aircon_rules import HEADER, render


def test_aircon_rules_are_current():
    assert HEADER.read_text(encoding="utf-8") == render(), "Run python tools/generate_aircon_rules.py"
