"""Distinguish total and insured losses in the outage evidence shown to respondents."""

from catmodel.resources import data_path
from catmodel.scenarios.base_rates import SourceCardsFile
from catmodel.yaml_io import safe_load


def test_crowdstrike_anchor_separates_direct_and_insured_loss():
    cards = SourceCardsFile.model_validate(
        safe_load(data_path("elicitation_source_cards.yaml").read_text())
    )
    (outage,) = [
        card
        for card in cards.scenario_cards("service_outage_degradation")
        if card.card_id == "crowdstrike-outage-2024"
    ]
    text = " ".join(outage.text.split())
    assert "Fortune 500" in text and "5.4B" in text
    assert any(
        amount in text for amount in ("0.54-$1.08B", "0.54-1.08B", "0.54B-1.08B")
    )
    assert "5.4B insured" not in text and "5.4B in insured" not in text
