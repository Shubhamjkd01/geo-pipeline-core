"""Hard Routing Policy Rules and Pre-Execution Step Validator.

Implements Rules 1 through 7 to strictly constrain routing before model dispatch.
Prevents unconstrained LLM hallucinations and rejects invalid plans deterministically.
"""
import re
from typing import Optional, Dict, Any, Tuple
from backend.app.controller.state import InputConfigurationState, PlanStep, ExecutionPlan
from backend.app.controller.capability_registry import CapabilityRegistry, SPECIALIST_CAPABILITIES


class PolicyViolationError(ValueError):
    """Raised when an execution step violates hard policy rules or input requirements."""
    pass


class PolicyRulesEngine:
    """Enforces deterministic constraints on routing and validates planned execution steps."""

    @staticmethod
    def build_plan_for_state(state: InputConfigurationState) -> Tuple[Optional[ExecutionPlan], Optional[str]]:
        """Evaluate InputConfigurationState against Hard Rules 1-7 and return a strictly validated ExecutionPlan.
        
        Returns:
            Tuple of (ExecutionPlan, error_message)
        """
        query_lower = state.query.lower().strip()
        num_imgs = state.num_images

        # Check for temporal change query keywords
        is_change_query = bool(re.search(
            r"\b(change|what changed|has.*changed|difference|before and after|expansion|deforestation|flood damage|damage|compared to)\b",
            query_lower
        ))
        
        # Check for multisensor joint query keywords
        is_joint_multisensor_query = bool(re.search(
            r"\b(optical\s*\+\s*sar|optical and sar|sar and optical|jointly|multisensor|multi-sensor|sentinel-1 and sentinel-2|radar and optical)\b",
            query_lower
        ))

        # Check for grounding / segmentation keywords
        is_grounding_query = bool(re.search(
            r"\b(segment|mask|ground|bounding box|locate|where is|delineate|outline)\b",
            query_lower
        ))

        # Check for captioning keywords
        is_caption_query = bool(re.search(
            r"\b(describe|caption|summarize the scene|overview of)\b",
            query_lower
        ))

        # ----------------------------------------------------------------------
        # RULE 7 Check: Invalid inputs / Missing observations
        # ----------------------------------------------------------------------
        if is_change_query and num_imgs < 2:
            return None, (
                "Validation Error (Rule 7 / Rule 5): Temporal change analysis requires two distinct "
                f"observation rasters (T1 baseline and T2 target). Provided only {num_imgs} image. "
                "Cannot perform change detection on a single image."
            )

        if num_imgs == 0:
            return None, "Validation Error: No satellite imagery or GeoTIFF files were provided."

        # ----------------------------------------------------------------------
        # RULE 4: S1 + S2 + Joint Query -> EarthMind Multisensor Path
        # ----------------------------------------------------------------------
        if state.is_multisensor_pair or (num_imgs >= 2 and is_joint_multisensor_query):
            if num_imgs < 2:
                return None, (
                    "Validation Error: Optical+SAR multisensor reasoning requires both a Sentinel-1 SAR raster "
                    f"and a Sentinel-2 Optical raster. Only {num_imgs} image provided."
                )

            plan = ExecutionPlan(
                intent="optical_sar_analysis",
                capability_id="EARTHMIND_MULTISENSOR",
                rationale="Rule 4: Paired optical and SAR observations routed to EarthMind-4B multisensor path.",
                inputs=["S1", "S2"],
                steps=[
                    PlanStep(
                        step_id=1,
                        tool="earthmind",
                        model_id="optical_sar_earthmind_4b",
                        task="optical_sar_analysis",
                        inputs={"optical": "S2", "sar": "S1"},
                        parameters={}
                    )
                ]
            )
            return plan, None

        # ----------------------------------------------------------------------
        # RULE 5 & 6: T1 + T2 + Change Query -> TEOChat Bi-Temporal
        # ----------------------------------------------------------------------
        if state.is_temporal_pair or (num_imgs >= 2 and is_change_query):
            # Check localization sub-intent (Rule 6)
            is_localization = "where" in query_lower or "localize" in query_lower or "mask" in query_lower
            task_type = "temporal_change_with_localization" if is_localization else "change_vqa"
            
            plan = ExecutionPlan(
                intent=task_type,
                capability_id="TEOCHAT_TEMPORAL",
                rationale=(
                    "Rule 6: Temporal change with localization routed to TEOChat for semantic reasoning. "
                    "(Spatial change mask tool is not fabricated; textual spatial reasoning returned)."
                    if is_localization else
                    "Rule 5: Bi-temporal observation pair (T1, T2) routed to TEOChat for temporal change analysis."
                ),
                inputs=["T1", "T2"],
                steps=[
                    PlanStep(
                        step_id=1,
                        tool="teochat",
                        model_id="change_analysis_teochat_v1",
                        task="change_vqa",
                        inputs={"t1": "T1", "t2": "T2"},
                        parameters={}
                    )
                ]
            )
            return plan, None

        # Prevent wrong model selection: If user uploaded 2 images but asked a single-image question
        if num_imgs >= 2:
            # Ambiguous pair: neither explicitly S1+S2 nor T1+T2
            return None, (
                "Validation Error (Ambiguous Multi-Image Input): Received multiple rasters but could not "
                "disambiguate between an S1+S2 multisensor pair or a T1+T2 temporal pair based on metadata or query. "
                "Please specify query intent or upload either a temporal pair or an optical+SAR pair."
            )

        # ----------------------------------------------------------------------
        # RULE 3: Single Image + Grounding / Segmentation -> EarthMind Grounding
        # ----------------------------------------------------------------------
        if num_imgs == 1 and is_grounding_query:
            plan = ExecutionPlan(
                intent="spatial_grounding",
                capability_id="EARTHMIND_SINGLE_IMAGE",
                rationale="Rule 3: Single image grounding / segmentation query routed to EarthMind-4B.",
                inputs=["image"],
                steps=[
                    PlanStep(
                        step_id=1,
                        tool="earthmind",
                        model_id="rs_vqa_earthmind_4b",
                        task="segmentation",
                        inputs={"image": "input_0"},
                        parameters={"predict_mask": True}
                    )
                ]
            )
            return plan, None

        # ----------------------------------------------------------------------
        # RULE 2: Single Image + Caption -> EarthMind Captioning
        # ----------------------------------------------------------------------
        if num_imgs == 1 and is_caption_query:
            plan = ExecutionPlan(
                intent="scene_captioning",
                capability_id="EARTHMIND_SINGLE_IMAGE",
                rationale="Rule 2: Single image scene description routed to EarthMind-4B captioning mode.",
                inputs=["image"],
                steps=[
                    PlanStep(
                        step_id=1,
                        tool="earthmind",
                        model_id="rs_vqa_earthmind_4b",
                        task="captioning",
                        inputs={"image": "input_0"},
                        parameters={}
                    )
                ]
            )
            return plan, None

        # ----------------------------------------------------------------------
        # RULE 1: Single Image + VQA -> EarthMind VQA
        # ----------------------------------------------------------------------
        if num_imgs == 1:
            plan = ExecutionPlan(
                intent="visual_question_answering",
                capability_id="EARTHMIND_SINGLE_IMAGE",
                rationale="Rule 1: Single image visual question answering routed to EarthMind-4B.",
                inputs=["image"],
                steps=[
                    PlanStep(
                        step_id=1,
                        tool="earthmind",
                        model_id="rs_vqa_earthmind_4b",
                        task="vqa",
                        inputs={"image": "input_0"},
                        parameters={}
                    )
                ]
            )
            return plan, None

        return None, "Validation Error: Unsupported input configuration or unroutable query intent."

    @staticmethod
    def validate_step(step: PlanStep, state: InputConfigurationState) -> None:
        """Enforce strict pre-execution contract validation on a plan step before dispatch."""
        # 1. Model existence check
        valid_models = {spec.primary_model_id for spec in SPECIALIST_CAPABILITIES.values()}
        if step.model_id not in valid_models:
            raise PolicyViolationError(
                f"Policy Violation: Unknown or unregistered model_id '{step.model_id}'. "
                f"Allowed models: {list(valid_models)}"
            )

        # 2. Tool-model binding check
        if step.tool == "earthmind" and "earthmind" not in step.model_id:
            raise PolicyViolationError(f"Policy Violation: Tool 'earthmind' cannot execute '{step.model_id}'")
        if step.tool == "teochat" and "teochat" not in step.model_id:
            raise PolicyViolationError(f"Policy Violation: Tool 'teochat' cannot execute '{step.model_id}'")

        # 3. Input count and modality validation
        if step.tool == "teochat":
            if state.num_images < 2:
                raise PolicyViolationError(
                    f"Policy Violation: TEOChat requires exactly 2 temporal images, but state contains {state.num_images}."
                )

        if step.tool == "earthmind" and step.task == "optical_sar_analysis":
            if state.num_images < 2:
                raise PolicyViolationError(
                    f"Policy Violation: EarthMind multisensor requires 2 rasters (optical and SAR), found {state.num_images}."
                )

        if step.tool == "earthmind" and step.task in ["vqa", "captioning", "segmentation"]:
            if state.num_images != 1:
                raise PolicyViolationError(
                    f"Policy Violation: EarthMind single-image specialist requires exactly 1 raster, found {state.num_images}."
                )
