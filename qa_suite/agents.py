"""
Isolated QA Suite Agents:
  1. Context & Doc Ingestion Agent
  2. Exploratory & Execution Planner Agent
  3. Pre-Flight Validator & Post-Step Oversight Agent
  4. Test Case Compiler & Auditor Agent
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from .config import QA_SETTINGS
from .protocol import (
    ActionType,
    AssertOperator,
    DomSnapshotPayload,
    SheetTestCase,
)

DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b(delete|remove\s+account|destroy|drop|wipe|terminate|pay\s+now|checkout|purchase|transfer\s+funds|confirm\s+payment)\b",
    re.IGNORECASE,
)
AUTH_GATE_RE = re.compile(
    r"\b(captcha|recaptcha|hcaptcha|turnstile|verify\s+you\s+are\s+human|2fa|two-factor|one-time\s+password|authenticator\s+code|enter\s+otp)\b",
    re.IGNORECASE,
)


class DocIngestionOutput(BaseModel):
    summary: str
    rules: List[str] = Field(default_factory=list)
    edge_cases: List[str] = Field(default_factory=list)
    exploratory_goals: List[str] = Field(default_factory=list)


class PlannedActionOutput(BaseModel):
    completed: bool = False
    goal_achieved: bool = False
    action: Optional[ActionType] = None
    tab_index: int = 0
    target: Optional[str] = None
    value: Optional[str] = None
    assert_op: Optional[AssertOperator] = None
    rationale: str = ""
    expected_change: str = ""
    confidence: str = "high"
    requires_human: bool = False
    intervention_reason: str = ""
    summary: str = ""


class VerificationOutput(BaseModel):
    passed: bool
    checked_criteria: str
    failure_reason: str = ""
    learned_note: str = ""


class CompiledTestCaseOutput(BaseModel):
    featureModule: str = "Exploratory"
    testDescription: str
    preCondition: str = ""
    stepsToReproduce: str
    testData: str = ""
    expectedResult: str
    severity: str = ""
    recommendation: str = ""


class PreFlightDecision(BaseModel):
    allowed: bool
    requires_human: bool = False
    reason: str = ""


def extract_origin(url: str) -> str:
    if not url:
        return "global"
    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "global"


def run_preflight_checks(
    proposal: PlannedActionOutput,
    snapshot: Optional[DomSnapshotPayload],
) -> PreFlightDecision:
    """
    Deterministic Pre-Flight Gate before sending EXECUTE_ACTION to the worker.
    Prevents destructive clicks, catches 2FA/CAPTCHA gates, and confirms element refs.
    """
    if proposal.requires_human:
        return PreFlightDecision(
            allowed=False,
            requires_human=True,
            reason=proposal.intervention_reason or "LOW_CONFIDENCE",
        )

    if snapshot and AUTH_GATE_RE.search(snapshot.a11yTree or ""):
        return PreFlightDecision(
            allowed=False,
            requires_human=True,
            reason="2FA / CAPTCHA detected on page",
        )

    if proposal.action in {"click", "press"}:
        target_label = f"{proposal.target or ''} {proposal.rationale}".strip()
        if snapshot and proposal.target:
            ref_key = proposal.target.replace("[ref=", "").replace("]", "").strip()
            for el in snapshot.elements:
                if el.ref == ref_key or el.selector == proposal.target:
                    target_label = f"{target_label} {el.name}".strip()
                    break
        if DESTRUCTIVE_KEYWORDS_RE.search(target_label):
            return PreFlightDecision(
                allowed=False,
                requires_human=True,
                reason="DESTRUCTIVE_ACTION",
            )

    if proposal.confidence.lower() == "low":
        return PreFlightDecision(
            allowed=False,
            requires_human=True,
            reason="LOW_CONFIDENCE",
        )

    if snapshot and proposal.action in {"click", "fill"} and proposal.target:
        ref_match = re.fullmatch(r"\[?(?:ref=)?(e\d+)\]?", proposal.target.strip())
        if ref_match and snapshot.elements:
            ref_id = ref_match.group(1)
            known_refs = {el.ref for el in snapshot.elements}
            if ref_id not in known_refs:
                return PreFlightDecision(
                    allowed=False,
                    requires_human=False,
                    reason=f"Target ref {ref_id} does not exist in active DOM snapshot.",
                )

    return PreFlightDecision(allowed=True)


class QAAgentSuite:
    """Wraps the 4 structured QA agents with lazy ChatOpenAI initialization & model fallback."""

    _working_model: Optional[str] = None

    def __init__(self, llm: Optional[Any] = None, settings: Optional[Any] = None):
        self._llm = llm
        self._settings = settings

    def _build_llm(self, model_name: str) -> Any:
        from langchain_openai import ChatOpenAI

        cfg = self._settings or QA_SETTINGS
        return ChatOpenAI(
            model=model_name,
            base_url=cfg.llm_base_url,
            temperature=0.1,
            max_retries=0,
        )

    @staticmethod
    def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)

    async def _invoke_model_structured(
        self,
        llm: Any,
        schema: type[BaseModel],
        system_prompt: str,
        user_content: Any,
    ) -> Any:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            structured = llm.with_structured_output(schema)
            res = await structured.ainvoke(messages)
            if res is not None:
                return res
        except Exception as exc:
            msg = str(exc).lower()
            if "no valid upstream" in msg or "model_not_found" in msg or "401" in msg or "403" in msg:
                raise
            # Fall back to plain JSON instruction if strict tool/json_schema mode is unsupported.

        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        json_messages = [
            {
                "role": "system",
                "content": f"{system_prompt}\nReturn ONLY valid JSON matching this schema:\n{schema_json}",
            },
            {"role": "user", "content": user_content},
        ]
        reply = await llm.ainvoke(json_messages)
        content = getattr(reply, "content", reply)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        parsed = self._extract_json_payload(str(content))
        return schema.model_validate(parsed)

    async def _invoke_structured(
        self,
        schema: type[BaseModel],
        system_prompt: str,
        user_content: Any,
    ) -> Any:
        if self._llm is not None:
            return await self._invoke_model_structured(self._llm, schema, system_prompt, user_content)

        cfg = self._settings or QA_SETTINGS
        candidates = list(cfg.candidate_models or [cfg.model_name])
        if QAAgentSuite._working_model and QAAgentSuite._working_model in candidates:
            ordered = [QAAgentSuite._working_model] + [
                m for m in candidates if m != QAAgentSuite._working_model
            ]
        else:
            ordered = candidates

        errors: List[str] = []
        for model_name in ordered:
            llm = self._build_llm(model_name)
            try:
                result = await self._invoke_model_structured(llm, schema, system_prompt, user_content)
                QAAgentSuite._working_model = model_name
                return result
            except Exception as exc:
                errors.append(f"{model_name}: {type(exc).__name__}: {str(exc)[:140]}")
                if QAAgentSuite._working_model == model_name:
                    QAAgentSuite._working_model = None
                continue

        raise RuntimeError("No QA model succeeded. " + " | ".join(errors[:3]))

    async def ingest_document(self, title: str, text: str) -> DocIngestionOutput:
        prompt = (
            "You are Nebula's QA Context & Doc Ingestion Agent. "
            "Extract concise business rules, edge cases, and concrete browser exploratory testing goals "
            "from the specification document."
        )
        content = f"Document Title: {title}\n\nContent:\n{text[:18000]}"
        return await self._invoke_structured(DocIngestionOutput, prompt, content)

    async def plan_next_action(
        self,
        *,
        mode: str,
        goal: str,
        snapshot: Optional[DomSnapshotPayload],
        docs_context: List[Dict[str, Any]],
        app_memories: List[Dict[str, Any]],
        history_steps: List[Dict[str, Any]],
        steering_notes: List[str],
        test_case: Optional[SheetTestCase] = None,
    ) -> PlannedActionOutput:
        prompt = (
            "You are Nebula's Exploratory & Execution Planner Agent.\n"
            "Propose the SINGLE next browser action using exact element refs (e.g., 'e1') from activeTab.elements or CSS selectors.\n"
            "Available actions: click, fill, goto, new_tab, switch_tab, assert, press, wait.\n"
            "RULES:\n"
            "1. In DETERMINISTIC mode, follow testCase.preCondition, testCase.stepsToReproduce, and testCase.testData strictly step by step.\n"
            "2. If the browser is not yet on the page required by preCondition, navigate there first (e.g. via goto or click) before testing.\n"
            "3. Do NOT set completed=true until all steps in stepsToReproduce are executed (or a clear blocking defect stops execution) AND you have verified testCase.expectedResult against the observed activeTab DOM and screenshot.\n"
            "4. When completed=true, write `summary` as a concise, factual Actual Result comparing what you ACTUALLY observed on screen (URL, visible UI text/error/state) against Expected Result. Never fabricate unseen behavior.\n"
            "5. Only set requires_human=true if you genuinely hit 2FA, CAPTCHA, payment, destructive actions, or insurmountable ambiguity."
        )

        context_payload = {
            "mode": mode,
            "goal": goal,
            "testCase": test_case.model_dump() if test_case else None,
            "docsContext": [
                {
                    "title": d.get("title"),
                    "rules": d.get("rules", [])[:10],
                    "edgeCases": d.get("edgeCases", [])[:10],
                }
                for d in docs_context
            ],
            "appMemory": app_memories[:10],
            "steeringNotes": steering_notes,
            "recentSteps": [
                {
                    "stepId": s.get("step_id"),
                    "action": s.get("action"),
                    "target": s.get("target"),
                    "execStatus": s.get("exec_status"),
                    "execDetail": s.get("exec_detail"),
                    "verificationPassed": s.get("verification_passed"),
                }
                for s in history_steps[-12:]
            ],
            "activeTab": {
                "tabIndex": snapshot.tabIndex if snapshot else 0,
                "url": snapshot.url if snapshot else "",
                "title": snapshot.title if snapshot else "",
                "a11yTree": (snapshot.a11yTree[:12000] if snapshot else ""),
                "elements": [el.model_dump() for el in (snapshot.elements[:80] if snapshot else [])],
            },
        }

        text_block = json.dumps(context_payload, ensure_ascii=False)
        if snapshot and snapshot.screenshotB64:
            user_content: Any = [
                {"type": "text", "text": text_block},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{snapshot.screenshotB64}"},
                },
            ]
        else:
            user_content = text_block

        return await self._invoke_structured(PlannedActionOutput, prompt, user_content)

    async def verify_step(
        self,
        *,
        goal: str,
        step_action: str,
        step_target: Optional[str],
        expected_change: str,
        exec_status: str,
        exec_detail: str,
        snapshot: Optional[DomSnapshotPayload],
    ) -> VerificationOutput:
        if exec_status == "ERROR":
            return VerificationOutput(
                passed=False,
                checked_criteria=expected_change or f"{step_action} {step_target or ''}".strip(),
                failure_reason=exec_detail or "Worker reported step execution error.",
            )

        prompt = (
            "You are Nebula's Post-Step Oversight & Verification Agent.\n"
            "Evaluate ONLY whether the SINGLE action just executed produced its expected immediate change (`expectedChange`).\n"
            "Do NOT mark an intermediate step (such as filling a field or clicking a link) as failed just because the entire end-to-end test goal is not finished yet.\n"
            "Optionally capture a concise reusable learned_note about UI behavior/selectors."
        )
        payload = {
            "action": step_action,
            "target": step_target,
            "expectedChange": expected_change,
            "execDetail": exec_detail,
            "url": snapshot.url if snapshot else "",
            "title": snapshot.title if snapshot else "",
            "a11yTree": snapshot.a11yTree[:10000] if snapshot else "",
        }
        text_block = json.dumps(payload, ensure_ascii=False)
        if snapshot and snapshot.screenshotB64:
            user_content: Any = [
                {"type": "text", "text": text_block},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{snapshot.screenshotB64}"},
                },
            ]
        else:
            user_content = text_block
        return await self._invoke_structured(VerificationOutput, prompt, user_content)

    async def compile_test_case(
        self,
        *,
        goal: str,
        steps: List[Dict[str, Any]],
        summary: str = "",
    ) -> CompiledTestCaseOutput:
        prompt = (
            "You are Nebula's Test Case Compiler & Auditor Agent. "
            "Strip failed detours from the trace and compile a clean, deterministic test case "
            "matching the Test_Suite spreadsheet columns."
        )
        clean_steps = [
            {
                "action": s.get("action"),
                "target": s.get("target"),
                "value": s.get("value"),
                "url": s.get("url"),
                "passed": bool(s.get("verification_passed")),
                "detail": s.get("exec_detail"),
            }
            for s in steps
        ]
        payload = {"goal": goal, "summary": summary, "steps": clean_steps}
        return await self._invoke_structured(CompiledTestCaseOutput, prompt, json.dumps(payload))
