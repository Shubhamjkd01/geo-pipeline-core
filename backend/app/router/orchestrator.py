"""Capability-Based Query Router and Execution Orchestrator.

The core brain of SatQuery.
Matches capabilities -> queries registry -> dispatches adapters -> executes fallbacks -> synthesizes scientific responses.
"""
import uuid
import time
import logging
from typing import Optional

from backend.app.schemas.query import SatQueryRequest
from backend.app.schemas.response import SatQueryResponse
from backend.app.schemas.contracts import StandardSpecialistInput, StandardSpecialistOutput
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry
from backend.app.router.intent_classifier import IntentClassifier
from backend.app.services.confidence_engine import ConfidenceEngine
from backend.app.services.evidence_engine import EvidenceEngine
from backend.app.services.trace_manager import TraceManager
from backend.app.services.synthesis import ScientificSynthesizer
from backend.app.controller.agent_controller import ControlledAgentController

logger = logging.getLogger("satquery.router.orchestrator")


class CapabilityOrchestrator:
    """Orchestrates capability-based query understanding, model selection, execution, and trace logging."""

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        model_registry: ModelRegistry,
        intent_classifier: Optional[IntentClassifier] = None,
        confidence_engine: Optional[ConfidenceEngine] = None,
        evidence_engine: Optional[EvidenceEngine] = None,
        synthesizer: Optional[ScientificSynthesizer] = None,
    ):
        self.cap_registry = capability_registry
        self.model_registry = model_registry
        self.classifier = intent_classifier or IntentClassifier()
        self.confidence_engine = confidence_engine or ConfidenceEngine()
        self.evidence_engine = evidence_engine or EvidenceEngine()
        self.synthesizer = synthesizer or ScientificSynthesizer()
        self.controlled_controller = ControlledAgentController(self.model_registry)

    async def execute_query(self, request: SatQueryRequest) -> SatQueryResponse:
        """Execute query lifecycle via the 11-stage Controlled Agentic Controller."""
        return await self.controlled_controller.execute_request(request)

        request_id = f"satq-{uuid.uuid4().hex[:10]}"
        trace = TraceManager(request_id=request_id, capability_requested=request.capability_override)

        # ----------------------------------------------------------------------
        # Step 1: Input Validation
        # ----------------------------------------------------------------------
        t0 = time.time()
        trace.add_step(
            name="input_validation",
            status="completed",
            duration_ms=(time.time() - t0) * 1000.0,
            details={
                "has_query": bool(request.query),
                "image_count": len(request.images),
                "image_keys": list(request.images.keys())[:12],
                "has_metadata": bool(request.metadata)
            }
        )

        # ----------------------------------------------------------------------
        # Step 2: Capability Resolution & Intent Classification
        # ----------------------------------------------------------------------
        t1 = time.time()
        capability_id, intent_conf, rationale = self.classifier.classify(
            query=request.query,
            images=request.images,
            capability_override=request.capability_override
        )

        trace.add_step(
            name="capability_resolution",
            status="completed",
            duration_ms=(time.time() - t1) * 1000.0,
            details={
                "capability_resolved": capability_id,
                "confidence": intent_conf,
                "rationale": rationale,
                "override_used": bool(request.capability_override)
            }
        )

        # ----------------------------------------------------------------------
        # Step 3: Model Selection via Dynamic Model Registry
        # ----------------------------------------------------------------------
        t2 = time.time()
        # Check if user specified an explicit model override for benchmarking
        if request.model_override:
            selected_model = self.model_registry.get_model(request.model_override)
        else:
            selected_model = self.model_registry.get_active_model_for_capability(capability_id)

        if not selected_model:
            # Fatal: No model registered for capability
            trace.set_resolution(capability=capability_id, model_id="none", model_version="none", runtime_type="none")
            trace.add_step(
                name="model_selection",
                status="failed",
                duration_ms=(time.time() - t2) * 1000.0,
                details={"error": f"No enabled model found for capability '{capability_id}'"}
            )
            return SatQueryResponse(
                request_id=request_id,
                status="failed",
                capability=capability_id,
                model_id="none",
                model_version="none",
                answer=f"Configuration Error: No active model registered for capability '{capability_id}'.",
                confidence=0.0,
                evidence=[],
                trace=trace.build_trace(),
                error=f"No active model found for capability '{capability_id}'."
            )

        adapter = self.model_registry.get_adapter(selected_model.id)
        endpoint_val = selected_model.runtime.get("endpoint")
        trace.set_resolution(
            capability=capability_id,
            model_id=selected_model.id,
            model_version=selected_model.version,
            runtime_type=selected_model.runtime.get("type", "unknown"),
            endpoint=endpoint_val
        )

        trace.add_step(
            name="model_selection",
            status="completed",
            duration_ms=(time.time() - t2) * 1000.0,
            details={
                "model_id": selected_model.id,
                "display_name": selected_model.display_name,
                "version": selected_model.version,
                "priority": selected_model.priority,
                "runtime_type": selected_model.runtime.get("type")
            }
        )

        # ----------------------------------------------------------------------
        # Step 4: Specialist Execution & Automatic Fallback Management
        # ----------------------------------------------------------------------
        specialist_input = StandardSpecialistInput(
            request_id=request_id,
            capability=capability_id,
            query=request.query,
            images=request.images,
            metadata=request.metadata,
            parameters=request.parameters,
        )

        t3 = time.time()
        specialist_output: Optional[StandardSpecialistOutput] = None
        execution_status = "completed"

        try:
            specialist_output = await adapter.predict(specialist_input)
            if specialist_output.status != "success":
                raise RuntimeError(specialist_output.error or "Specialist returned non-success status")

        except Exception as exc:
            logger.warning("Primary specialist '%s' failed: %s. Checking for fallback...", selected_model.id, exc)
            trace.mark_fallback(str(exc))
            trace.add_step(
                name="primary_specialist_execution",
                status="fallback_triggered",
                duration_ms=(time.time() - t3) * 1000.0,
                details={"primary_model_id": selected_model.id, "error": str(exc)}
            )

            # Look up configured fallback model
            fallback_model = self.model_registry.get_fallback_model(selected_model.id)
            if fallback_model:
                fallback_adapter = self.model_registry.get_adapter(fallback_model.id)
                t_fb = time.time()
                try:
                    specialist_output = await fallback_adapter.predict(specialist_input)
                    trace.add_step(
                        name="fallback_specialist_execution",
                        status="completed",
                        duration_ms=(time.time() - t_fb) * 1000.0,
                        details={
                            "fallback_model_id": fallback_model.id,
                            "version": fallback_model.version,
                            "status": specialist_output.status
                        }
                    )
                except Exception as fb_exc:
                    logger.error("Fallback specialist '%s' also failed: %s", fallback_model.id, fb_exc)
                    execution_status = "failed"
            else:
                execution_status = "failed"

        if specialist_output is None or specialist_output.status == "failed":
            trace.add_step(
                name="specialist_execution",
                status="failed",
                duration_ms=(time.time() - t3) * 1000.0,
                details={"error": specialist_output.error if specialist_output else "Specialist failed to execute."}
            )
            return SatQueryResponse(
                request_id=request_id,
                status="failed",
                capability=capability_id,
                model_id=selected_model.id,
                model_version=selected_model.version,
                answer=f"Analysis Error from {selected_model.display_name}: {specialist_output.error if specialist_output and specialist_output.error else 'Model service failed.'}",
                confidence=None,
                evidence=[],
                trace=trace.build_trace(),
                error=specialist_output.error if specialist_output else "Specialist execution failed."
            )

        # ----------------------------------------------------------------------
        # Step 5: Evidence & Confidence Calibration Engine
        # ----------------------------------------------------------------------
        t4 = time.time()
        ranked_evidence = self.evidence_engine.filter_and_rank_evidence(specialist_output.evidence)
        confidence_breakdown = self.confidence_engine.calculate_confidence(
            inputs=specialist_input,
            output=specialist_output
        )
        final_confidence = confidence_breakdown.final_score if confidence_breakdown is not None else None

        trace.add_step(
            name="confidence_and_evidence_calibration",
            status="completed",
            duration_ms=(time.time() - t4) * 1000.0,
            details={
                "final_confidence": final_confidence,
                "model_signal": confidence_breakdown.model_signal if confidence_breakdown else None,
                "evidence_count": len(ranked_evidence)
            }
        )

        # ----------------------------------------------------------------------
        # Step 6: Scientific Answer Formatting
        # ----------------------------------------------------------------------
        t5 = time.time()
        final_answer = self.synthesizer.format_scientific_answer(
            capability=capability_id,
            raw_answer=specialist_output.answer,
            confidence=final_confidence,
            evidence=ranked_evidence,
            metadata=specialist_output.metadata
        )

        trace.add_step(
            name="response_synthesis",
            status="completed",
            duration_ms=(time.time() - t5) * 1000.0,
            details={"answer_length": len(final_answer)}
        )

        # ----------------------------------------------------------------------
        # Build Final Response
        # ----------------------------------------------------------------------
        return SatQueryResponse(
            request_id=request_id,
            status="success" if not trace.fallback_used else "partial",
            capability=capability_id,
            model_id=specialist_output.model_id,
            model_version=specialist_output.model_version,
            answer=final_answer,
            confidence=final_confidence,
            confidence_breakdown=confidence_breakdown,
            evidence=ranked_evidence,
            trace=trace.build_trace(),
            metadata=specialist_output.metadata,
            error=specialist_output.error
        )
