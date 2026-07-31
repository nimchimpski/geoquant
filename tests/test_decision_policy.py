from geoquant import decision_policy

def test_tactical_trim_signal():
    rules = {
        "trim": {
            "tactical_spike_5d": {"enabled": True, "threshold_return_5d": 0.05, "trim_fraction": 0.2},
            "tactical_spike_3d": {"enabled": True, "threshold_return_3d": 0.03, "trim_fraction": 0.1},
        }
    }
    # Should trigger 5d trim
    result = decision_policy.tactical_trim_signal(0.01, 0.06, rules)
    assert result["action"] == "trim"
    assert result["fraction"] == 0.2
    # Should trigger 3d trim
    result = decision_policy.tactical_trim_signal(0.04, 0.01, rules)
    assert result["fraction"] == 0.1
    # Should not trigger
    result = decision_policy.tactical_trim_signal(0.01, 0.01, rules)
    assert result["action"] == "hold"
    assert result["fraction"] == 0.0
    assert result["reason"] == "no_trim_signal"
