"""End-to-end pipeline stage implementations."""

from src.pipeline.doc_logger import doc_logging
from src.pipeline.run_state import RunStateTracker
from src.pipeline.resume import (
    StageMetadata,
    compute_metadata,
    is_stage_cached,
    read_metadata,
    write_metadata,
)
from src.pipeline.step0_classify import Step0Error, run_step0
from src.pipeline.step1_edges import Step1Error, run_step1
from src.pipeline.step1_5_prevalidate import run_step1_5
from src.pipeline.step1_6_select import Step1_6Result, run_step1_6
from src.pipeline.step2_extract import run_step2
from src.pipeline.step2_5_reextract import run_step2_5
from src.pipeline.step3_review import run_step3
from src.pipeline.step4_audit import run_step4
from src.pipeline.step17_final import FinalEnforcementError, run_final_enforcement
from src.pipeline.orchestrator import (
    BatchResult,
    DocumentResult,
    run_batch,
    run_document,
)

__all__ = [
    # logging
    "doc_logging",
    "RunStateTracker",
    # resume
    "StageMetadata",
    "compute_metadata",
    "is_stage_cached",
    "read_metadata",
    "write_metadata",
    # stages
    "Step0Error",
    "run_step0",
    "Step1Error",
    "run_step1",
    "run_step1_5",
    "Step1_6Result",
    "run_step1_6",
    "run_step2",
    "run_step2_5",
    "run_step3",
    "run_step4",
    "FinalEnforcementError",
    "run_final_enforcement",
    # orchestrator
    "DocumentResult",
    "BatchResult",
    "run_document",
    "run_batch",
]
