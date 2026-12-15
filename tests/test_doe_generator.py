"""Unit tests for DoE run-sheet generation, exports, and Step 2 plan serialization."""

from __future__ import annotations

import io

import openpyxl

from src.doe_generator import (
    build_sample_allocation_table,
    export_doe_to_excel_bytes,
    generate_doe_run_sheet,
    generate_protocol_markdown,
)
from src.evaluation.bayesian_lmm import ThreeWayBayesianLMMEvaluator
from src.evaluation.tost import TwoWayTOSTEvaluator
from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    SharedUncertainty,
    SiteDesignSpec,
    SiteUncertainty,
    TransferPlan,
    VarianceComponent,
)
from src.power_analysis import analyze_power


def _build_sample_plan(transfer_type: str = "three_way", pairing: str = "paired", run_structure: str = "crossed"):
    names = ["Site A", "Site B"] if transfer_type == "two_way" else ["Site A", "Site B", "Site C"]
    sites = {
        name: SiteUncertainty(
            site_name=name,
            mean=100.0,
            run_sd=VarianceComponent(sd=0.5, df=15.0),
            rep_sd=VarianceComponent(sd=0.4, df=25.0),
        )
        for name in names
    }
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.8, df=12.0))
    criteria = EquivalenceCriteria(
        transfer_type=transfer_type,  # type: ignore[arg-type]
        lower_margin=-2.0,
        upper_margin=2.0,
        use_assurance_power=False,
        n_mc_sims=500,
    )
    design = DesignSpec(
        n_items=3,
        n_runs=2,
        n_reps=2,
        pairing=pairing,  # type: ignore[arg-type]
        run_structure=run_structure,  # type: ignore[arg-type]
        analyst_names=["Alice", "Bob"],
    )
    pr = analyze_power(sites, shared, criteria, design)
    return TransferPlan.create(
        title="Test Method Transfer",
        method_name="HPLC Potency",
        analyte_unit="% LC",
        transfer_type=transfer_type,  # type: ignore[arg-type]
        sites=sites,
        shared_uncertainty=shared,
        criteria=criteria,
        design=design,
        power_result=pr,
    )


def test_doe_run_sheet_counts_and_pairing():
    plan_paired = _build_sample_plan("three_way", pairing="paired", run_structure="crossed")
    rs = generate_doe_run_sheet(plan_paired, randomize_within_run=True, seed=7)
    # 3 sites * 3 items * 2 runs * 2 reps = 36
    assert len(rs) == 36
    assert rs["item_id"].nunique() == 3  # shared across all 3 sites
    assert rs["observed_value"].isna().all()

    alloc = build_sample_allocation_table(rs)
    assert len(alloc) == 3
    assert (alloc["Total_Measurements"] == 12).all()

    plan_unpaired = _build_sample_plan("two_way", pairing="unpaired", run_structure="nested")
    rs2 = generate_doe_run_sheet(plan_unpaired, randomize_within_run=True, seed=7)
    assert len(rs2) == 24
    assert rs2["item_id"].nunique() == 6  # 3 unique items per site * 2 sites
    assert rs2["run_id"].nunique() == 12  # nested: 2 runs * 3 items * 2 sites


def test_excel_markdown_json_exports_and_step2_schema():
    plan = _build_sample_plan("three_way", pairing="paired", run_structure="crossed")
    rs = generate_doe_run_sheet(plan, randomize_within_run=True, seed=42)

    # Excel workbook sheets
    xlsx_bytes = export_doe_to_excel_bytes(plan, rs)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Protocol_Summary" in wb.sheetnames
    assert "Master_Run_Sheet" in wb.sheetnames
    assert "Sample_Allocation" in wb.sheetnames
    assert len(wb.sheetnames) == 6  # summary + master + 3 site sheets + allocation

    # Markdown report
    md = generate_protocol_markdown(plan, rs)
    assert plan.plan_id in md
    assert "Bayesian Linear Mixed Model" in md

    # JSON round-trip
    raw_json = plan.to_json()
    restored = TransferPlan.from_json(raw_json)
    assert restored.plan_id == plan.plan_id
    assert restored.design.n_items == plan.design.n_items
    assert restored.power_result is not None

    # Step 2 Evaluator schema validation passes directly on populated run-sheet
    rs_filled = rs.copy()
    rs_filled["observed_value"] = 100.0
    eval_3 = ThreeWayBayesianLMMEvaluator()
    assert eval_3.validate_data(restored, rs_filled) == []

    plan_2 = _build_sample_plan("two_way")
    rs_2 = generate_doe_run_sheet(plan_2)
    rs_2["observed_value"] = 100.0
    eval_2 = TwoWayTOSTEvaluator()
    assert eval_2.validate_data(plan_2, rs_2) == []


def test_unbalanced_doe_run_sheet_exports_and_roundtrip():
    sites = {
        name: SiteUncertainty(
            site_name=name,
            mean=100.0,
            run_sd=VarianceComponent(sd=0.4, df=15.0),
            rep_sd=VarianceComponent(sd=0.3, df=25.0),
        )
        for name in ["Site A", "Site B", "Site C"]
    }
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=12.0))
    criteria = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-2.0,
        upper_margin=2.0,
        use_assurance_power=False,
        n_mc_sims=400,
    )
    design = DesignSpec(
        pairing="paired",
        run_structure="crossed",
        unbalanced=True,
        site_designs={
            "Site A": SiteDesignSpec(n_items=5, n_runs=3, n_reps=2),  # 30 obs
            "Site B": SiteDesignSpec(n_items=4, n_runs=2, n_reps=2),  # 16 obs
            "Site C": SiteDesignSpec(n_items=3, n_runs=2, n_reps=1),  # 6 obs
        },
    )
    pr = analyze_power(sites, shared, criteria, design)
    plan = TransferPlan.create(
        title="Unbalanced 3-Way Transfer",
        method_name="HPLC Assay",
        analyte_unit="% LC",
        transfer_type="three_way",
        sites=sites,
        shared_uncertainty=shared,
        criteria=criteria,
        design=design,
        power_result=pr,
    )
    rs = generate_doe_run_sheet(plan, randomize_within_run=True, seed=99)
    assert len(rs) == 30 + 16 + 6
    assert (rs["site"] == "Site A").sum() == 30
    assert (rs["site"] == "Site B").sum() == 16
    assert (rs["site"] == "Site C").sum() == 6
    # Shared paired items Lot-01..Lot-05 exist; Lot-01..Lot-03 are at all 3 sites
    assert rs["item_id"].nunique() == 5

    alloc = build_sample_allocation_table(rs)
    lot01 = alloc.loc[alloc["item_id"] == "Lot-01"].iloc[0]
    lot05 = alloc.loc[alloc["item_id"] == "Lot-05"].iloc[0]
    assert lot01["Site A"] == 6 and lot01["Site B"] == 4 and lot01["Site C"] == 2
    assert lot05["Site A"] == 6 and lot05["Site B"] == 0 and lot05["Site C"] == 0

    md = generate_protocol_markdown(plan, rs)
    assert "Unbalanced (site-specific counts)" in md
    assert "| Site A | 5 | 3 | 2 | 30 |" in md

    xlsx_bytes = export_doe_to_excel_bytes(plan, rs)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert len(wb.sheetnames) == 6

    restored = TransferPlan.from_json(plan.to_json())
    assert restored.design.unbalanced is True
    assert restored.design.for_site("Site C").observations == 6
