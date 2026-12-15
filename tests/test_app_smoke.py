"""Headless Streamlit AppTest smoke tests verifying UI rendering in 2-way and 3-way modes."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_renders_two_way_default():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_app_switches_to_three_way_and_relative_scale():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Three-Way Parallel (A → B & C | Bayesian LMM)")
    at.sidebar.radio[1].set_value("Relative / % (Log-transformed / Ratio)")
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_app_unbalanced_mode_two_way_and_three_way():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    at.checkbox(key="ui_design_unbalanced").set_value(True)
    at.run()
    assert not at.exception
    at.number_input(key="ui_unbal_items_1").set_value(3)
    at.number_input(key="ui_unbal_reps_1").set_value(1)
    at.run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Three-Way Parallel (A → B & C | Bayesian LMM)")
    at.run()
    assert not at.exception
    assert at.number_input(key="ui_unbal_items_2") is not None


def test_app_tab4_runs_two_way_tost_and_three_way_bayesian_lmm():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Simulate equivalent 2-way data and run TOST evaluation
    at.button(key="btn_sim_pass").click()
    at.run()
    assert not at.exception
    at.button(key="btn_run_evaluation").click()
    at.run()
    assert not at.exception
    assert at.session_state["eval_result"] is not None
    assert at.session_state["eval_result"].method == "Two-Way Hierarchical TOST"

    # Switch to 3-way, simulate equivalent data, and run PyMC Bayesian LMM
    at.sidebar.radio[0].set_value("Three-Way Parallel (A → B & C | Bayesian LMM)")
    at.run()
    at.button(key="btn_sim_pass").click()
    at.run()
    at.number_input(key="mcmc_chains").set_value(2)
    at.number_input(key="mcmc_warm").set_value(200)
    at.number_input(key="mcmc_draws").set_value(400)
    at.button(key="btn_run_evaluation").click()
    at.run(timeout=60)
    assert not at.exception
    assert at.session_state["eval_result"] is not None
    assert at.session_state["eval_result"].method == "Three-Way Bayesian LMM (PyMC + ArviZ)"
