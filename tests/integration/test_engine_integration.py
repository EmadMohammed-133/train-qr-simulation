from __future__ import annotations

import pandas as pd
import pytest

from sim.engine import PAX_COLUMNS, TRAIN_COLUMNS, run_simulation


@pytest.fixture
def sample_config() -> dict:
    return {
        "sim": {"day_minutes": 1140},
        "network": {"departures": [60, 120, 180], "seats": 500},
        "resources": {"windows": 12, "gates": 4},
        "groups": {"size_probs": [0.50, 0.25, 0.13, 0.12]},
        "policy": {"name": "baseline"},
        "_stub_groups": 30,
    }


def test_output_schemas_and_columns(sample_config: dict) -> None:
    pax_df, train_df, monitor = run_simulation(sample_config, seed=42)

    assert list(pax_df.columns) == PAX_COLUMNS
    assert list(train_df.columns) == TRAIN_COLUMNS
    assert len(train_df) == len(sample_config["network"]["departures"])
    assert len(pax_df) == sample_config["_stub_groups"]
    assert len(monitor.records) > 0


def test_crn_reproducibility_with_same_seed(sample_config: dict) -> None:
    pax_1, train_1, mon_1 = run_simulation(sample_config, seed=101)
    pax_2, train_2, mon_2 = run_simulation(sample_config, seed=101)

    pd.testing.assert_frame_equal(pax_1, pax_2)
    pd.testing.assert_frame_equal(train_1, train_2)
    assert mon_1.records == mon_2.records


def test_different_seeds_produce_different_runs(sample_config: dict) -> None:
    pax_1, _, _ = run_simulation(sample_config, seed=101)
    pax_2, _, _ = run_simulation(sample_config, seed=202)

    assert not pax_1.equals(pax_2)


@pytest.mark.parametrize("policy_name", ["baseline", "qr_strict", "qr_realloc"])
def test_all_policies_execute_valid_statuses(sample_config: dict, policy_name: str) -> None:
    cfg = {**sample_config, "policy": {"name": policy_name}}
    pax_df, train_df, _ = run_simulation(cfg, seed=7)

    allowed_statuses = {"boarded", "rejected", "lost"}
    assert set(pax_df["status"].unique()).issubset(allowed_statuses)
    assert (train_df["boarded"] >= 0).all()
    assert (train_df["empty_seats"] >= 0).all()
    assert (train_df["load_factor"] >= 0.0).all()
