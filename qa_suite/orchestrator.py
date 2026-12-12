"""
Async QA Run Orchestrator connecting WebSocket workers, QA agents, `nebula_qa.db`,
and Google Sheets (`example.code.gs`).
"""

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .agents import QAAgentSuite, extract_origin, run_preflight_checks
from .config import QA_SETTINGS, QASettings
from .db import QADatabase
from .protocol import (
    DomSnapshotMessage,
    DomSnapshotPayload,
    ExecuteActionMessage,
    InterventionResumedMessage,
    LogStreamMessage,
    PingMessage,
    PongMessage,
    RequestInterventionMessage,
    RunCompleteMessage,
    RunStartedMessage,
    RunVerdict,
    SheetTestCase,
    StepResultMessage,
    TabInfo,
    TestMode,
    UserCommandMessage,
    VerificationStatusMessage,
    WorkerReadyMessage,
)
from .sheets_client import NebulaSheetsClient

SendFn = Callable[[Dict[str, Any]], Awaitable[None]]


@dataclass
class ActiveRunContext:
    run_id: str
    mode: TestMode
    goal: str
    app_origin: str
    tab_index: int = 0
    sheet_tab: Optional[str] = None
    test_case: Optional[SheetTestCase] = None
    paused: bool = False
    aborted: bool = False
    step_counter: int = 0
    retry_count: int = 0
    pending_step_id: Optional[str] = None
    pending_expected_change: str = ""
    pending_action: str = ""
    pending_target: Optional[str] = None
    steering_notes: List[str] = field(default_factory=list)
    queued_cases: List[SheetTestCase] = field(default_factory=list)


@dataclass
class WorkerSession:
    worker_id: str
    send: SendFn
    tabs: List[TabInfo] = field(default_factory=list)
    doc_ids: List[str] = field(default_factory=list)
    sheet_cases: Dict[str, SheetTestCase] = field(default_factory=dict)
    active_sheet_tab: Optional[str] = None
    snapshots: Dict[int, DomSnapshotPayload] = field(default_factory=dict)
    active_run: Optional[ActiveRunContext] = None
    last_run_id: Optional[str] = None


class QAOrchestrator:
    """Coordinates QA sessions without touching Nebula's user chat memory/history."""

    def __init__(
        self,
        *,
        db: Optional[QADatabase] = None,
        agents: Optional[QAAgentSuite] = None,
        sheets: Optional[NebulaSheetsClient] = None,
        settings: Optional[QASettings] = None,
    ):
        self.settings = settings or QA_SETTINGS
        self.db = db or QADatabase(self.settings.db_path)
        self.agents = agents or QAAgentSuite(settings=self.settings)
        self.sheets = sheets or NebulaSheetsClient(
            webapp_url=self.settings.sheet_webapp_url,
            token=self.settings.sheet_token,
        )
        self.sessions: Dict[str, WorkerSession] = {}
        self._lock = asyncio.Lock()

    def register_session(self, worker_id: str, send: SendFn) -> WorkerSession:
        session = WorkerSession(worker_id=worker_id, send=send)
        self.sessions[worker_id] = session
        return session

    def unregister_session(self, worker_id: str) -> None:
        self.sessions.pop(worker_id, None)

    async def _emit(self, session: WorkerSession, model: Any) -> None:
        await session.send(model.model_dump())

    async def _log(
        self,
        session: WorkerSession,
        level: str,
        message: str,
        run_id: Optional[str] = None,
    ) -> None:
        await self._emit(
            session,
            LogStreamMessage(runId=run_id, level=level, message=message),  # type: ignore[arg-type]
        )

    async def handle_raw_message(self, session: WorkerSession, raw: Dict[str, Any]) -> None:
        msg_type = raw.get("type")

        if msg_type == "PING":
            ping = PingMessage.model_validate(raw)
            await self._emit(session, PongMessage(ts=ping.ts))
            return

        if msg_type == "WORKER_READY":
            ready = WorkerReadyMessage.model_validate(raw)
            session.worker_id = ready.workerId or session.worker_id
            session.tabs = ready.tabs
            await self._log(
                session,
                "INFO",
                f"Nebula QA Suite ready for worker '{session.worker_id}' ({len(ready.tabs)} tab(s)).",
            )
            return

        if msg_type == "USER_COMMAND":
            cmd = UserCommandMessage.model_validate(raw)
            await self._handle_user_command(session, cmd)
            return

        if msg_type == "STEP_RESULT":
            res = StepResultMessage.model_validate(raw)
            await self._handle_step_result(session, res)
            return

        if msg_type == "DOM_SNAPSHOT":
            snap_msg = DomSnapshotMessage.model_validate(raw)
            await self._handle_dom_snapshot(session, snap_msg)
            return

        if msg_type == "INTERVENTION_RESUMED":
            resumed = InterventionResumedMessage.model_validate(raw)
            await self._handle_intervention_resumed(session, resumed)
            return

        await self._log(session, "WARN", f"Unknown message type from worker: {msg_type}")

    async def _handle_user_command(
        self, session: WorkerSession, cmd: UserCommandMessage
    ) -> None:
        name = cmd.command.strip().lower()
        payload = cmd.payload or {}

        if name == "/doc":
            doc_id = str(payload.get("docId") or "").strip()
            if doc_id and doc_id not in session.doc_ids:
                session.doc_ids.append(doc_id)
            await self._log(
                session,
                "AGENT",
                f"Attached reference doc {doc_id or payload.get('target')} to active QA session.",
            )
            return

        if name == "/sheet":
            subcommand = str(payload.get("subcommand") or "sync").strip().lower()
            if subcommand == "use":
                tab_name = str(payload.get("tab") or "").strip() or None
                session.active_sheet_tab = tab_name
                session.sheet_cases.clear()
                await self._log(
                    session,
                    "INFO",
                    f"Active sheet tab set to '{tab_name or 'Test_Suite'}'.",
                )
                return
            if subcommand == "tabs":
                await self._list_sheet_tabs(session)
                return

            target_tab = payload.get("tab") or session.active_sheet_tab
            await self._sync_sheet(
                session,
                module=payload.get("module"),
                sheet=target_tab,
                all_rows=bool(payload.get("all", False)),
            )
            return

        if name == "/run":
            target = str(payload.get("target") or "all").strip()
            target_tab = payload.get("tab") or session.active_sheet_tab
            await self._start_sheet_run(session, target, sheet=target_tab)
            return

        if name == "/explore":
            goal = str(payload.get("goal") or "").strip()
            tab_index = int(payload.get("tabIndex") or 0)
            tabs = [TabInfo.model_validate(t) for t in (payload.get("tabs") or [])]
            if tabs:
                session.tabs = tabs
            snap_raw = payload.get("snapshot")
            snapshot = DomSnapshotPayload.model_validate(snap_raw) if snap_raw else None
            if snapshot:
                session.snapshots[snapshot.tabIndex] = snapshot

            await self._start_run(
                session=session,
                mode="EXPLORATORY",
                goal=goal,
                tab_index=tab_index,
                snapshot=snapshot,
            )
            return

        if name == "/nebula":
            prompt_text = str(payload.get("prompt") or "").strip()
            if session.active_run and prompt_text:
                session.active_run.steering_notes.append(prompt_text)
                await self._log(
                    session,
                    "AGENT",
                    f"Recorded steering instruction for run {session.active_run.run_id}.",
                    run_id=session.active_run.run_id,
                )
            else:
                await self._log(session, "AGENT", f"Noted: {prompt_text}")
            return

        if name == "/pause":
            if session.active_run:
                session.active_run.paused = True
                self.db.update_run(session.active_run.run_id, status="PAUSED")
                await self._log(
                    session,
                    "WARN",
                    f"Paused run {session.active_run.run_id} for manual browser control.",
                    run_id=session.active_run.run_id,
                )
            return

        if name == "/save-case":
            run_id = cmd.runId or (session.active_run.run_id if session.active_run else session.last_run_id)
            if not run_id:
                await self._log(session, "WARN", "No exploratory run available to save.")
                return
            target_tab = payload.get("tab") or session.active_sheet_tab
            await self._compile_and_save_case(session, run_id, sheet=target_tab)
            return

        if name == "/abort":
            if session.active_run:
                run = session.active_run
                run.aborted = True
                run.paused = False
                trace_path = str(payload.get("tracePath") or "")
                await self._complete_run(
                    session,
                    run,
                    verdict="ABORTED",
                    summary="Aborted by user.",
                    trace_path=trace_path,
                )
            return

    async def _list_sheet_tabs(self, session: WorkerSession) -> None:
        if not self.sheets.is_configured:
            await self._log(
                session,
                "WARN",
                "QA_SHEET_WEBAPP_URL is not configured on Nebula; cannot list sheet tabs.",
            )
            return
        tabs = await self.sheets.list_sheet_tabs()
        await self._log(
            session,
            "INFO",
            f"Google Sheet tabs: {', '.join(tabs) if tabs else '(none)'}",
        )

    async def _sync_sheet(
        self,
        session: WorkerSession,
        module: Optional[str] = None,
        sheet: Optional[str] = None,
        all_rows: bool = False,
    ) -> List[SheetTestCase]:
        if not self.sheets.is_configured:
            await self._log(
                session,
                "WARN",
                "QA_SHEET_WEBAPP_URL is not configured on Nebula; cannot sync Google Sheet.",
            )
            return []

        cases = await self.sheets.fetch_test_cases(
            all_rows=all_rows, module=module, sheet=sheet
        )
        session.sheet_cases = {case.id: case for case in cases if case.id}
        tab_label = sheet or session.active_sheet_tab or "Test_Suite"
        await self._log(
            session,
            "INFO",
            f"Synced {len(cases)} case(s) from sheet tab '{tab_label}'.",
        )
        return cases

    @staticmethod
    def _build_sheet_case_goal(case: SheetTestCase) -> str:
        parts = [f"[{case.id}] {case.featureModule}: {case.testDescription}"]
        if case.preCondition:
            parts.append(f"Pre-Condition: {case.preCondition}")
        if case.stepsToReproduce:
            parts.append(f"Steps to Reproduce:\n{case.stepsToReproduce}")
        if case.testData:
            parts.append(f"Test Data: {case.testData}")
        if case.expectedResult:
            parts.append(f"Expected Result: {case.expectedResult}")
        return "\n".join(parts)

    async def _start_sheet_run(
        self, session: WorkerSession, target: str, sheet: Optional[str] = None
    ) -> None:
        target_tab = sheet or session.active_sheet_tab
        if not session.sheet_cases or (
            target_tab
            and all((c.sheetTab or "Test_Suite") != target_tab for c in session.sheet_cases.values())
        ):
            await self._sync_sheet(session, sheet=target_tab)

        if target.lower() == "all":
            queue = list(session.sheet_cases.values())
        else:
            found = session.sheet_cases.get(target)
            if not found:
                await self._log(
                    session,
                    "WARN",
                    f"Test case '{target}' not found in synced queue.",
                )
                return
            queue = [found]

        if not queue:
            await self._log(session, "INFO", "No pending test cases in queue.")
            return

        first = queue[0]
        remaining = queue[1:]
        await self._start_run(
            session=session,
            mode="DETERMINISTIC",
            goal=self._build_sheet_case_goal(first),
            tab_index=0,
            snapshot=None,
            test_case=first,
            queued_cases=remaining,
            sheet_tab=first.sheetTab or target_tab,
        )

    async def _start_run(
        self,
        *,
        session: WorkerSession,
        mode: TestMode,
        goal: str,
        tab_index: int,
        snapshot: Optional[DomSnapshotPayload],
        test_case: Optional[SheetTestCase] = None,
        queued_cases: Optional[List[SheetTestCase]] = None,
        sheet_tab: Optional[str] = None,
    ) -> None:
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        origin = extract_origin(snapshot.url if snapshot else "")
        resolved_sheet_tab = sheet_tab or (test_case.sheetTab if test_case else None) or session.active_sheet_tab
        run = ActiveRunContext(
            run_id=run_id,
            mode=mode,
            goal=goal,
            app_origin=origin,
            tab_index=tab_index,
            sheet_tab=resolved_sheet_tab,
            test_case=test_case,
            queued_cases=queued_cases or [],
        )
        session.active_run = run
        self.db.create_run(
            run_id=run_id,
            worker_id=session.worker_id,
            mode=mode,
            goal=goal,
            app_origin=origin,
            test_id=test_case.id if test_case else None,
            row_number=test_case.rowNumber if test_case else None,
            sheet_tab=resolved_sheet_tab,
        )

        await self._emit(
            session,
            RunStartedMessage(
                runId=run_id,
                testId=test_case.id if test_case else None,
                mode=mode,
                goal=goal,
            ),
        )

        if snapshot is not None:
            await self._plan_and_dispatch_next(session, run, snapshot)

    async def _handle_step_result(
        self, session: WorkerSession, res: StepResultMessage
    ) -> None:
        run = session.active_run
        if not run or run.run_id != res.runId:
            return
        self.db.update_step_execution(
            run_id=res.runId,
            step_id=res.stepId,
            exec_status=res.status,
            exec_detail=res.detail,
            url=res.url,
        )
        if res.status == "ERROR":
            await self._verify_and_advance(
                session=session,
                run=run,
                step_id=res.stepId,
                exec_status="ERROR",
                exec_detail=res.detail,
                snapshot=session.snapshots.get(res.tabIndex),
            )

    async def _handle_dom_snapshot(
        self, session: WorkerSession, snap_msg: DomSnapshotMessage
    ) -> None:
        snapshot = DomSnapshotPayload(
            tabIndex=snap_msg.tabIndex,
            url=snap_msg.url,
            title=snap_msg.title,
            a11yTree=snap_msg.a11yTree,
            elements=snap_msg.elements,
            screenshotB64=snap_msg.screenshotB64,
        )
        session.snapshots[snapshot.tabIndex] = snapshot

        run = session.active_run
        if not run or run.run_id != snap_msg.runId or run.paused or run.aborted:
            return

        if run.app_origin == "global" and snapshot.url:
            run.app_origin = extract_origin(snapshot.url)

        if snap_msg.stepId and run.pending_step_id == snap_msg.stepId:
            await self._verify_and_advance(
                session=session,
                run=run,
                step_id=snap_msg.stepId,
                exec_status="SUCCESS",
                exec_detail="",
                snapshot=snapshot,
            )
            return

        if run.pending_step_id is None and run.step_counter == 0:
            await self._plan_and_dispatch_next(session, run, snapshot)

    async def _verify_and_advance(
        self,
        *,
        session: WorkerSession,
        run: ActiveRunContext,
        step_id: str,
        exec_status: str,
        exec_detail: str,
        snapshot: Optional[DomSnapshotPayload],
    ) -> None:
        verification = await self.agents.verify_step(
            goal=run.goal,
            step_action=run.pending_action,
            step_target=run.pending_target,
            expected_change=run.pending_expected_change,
            exec_status=exec_status,
            exec_detail=exec_detail,
            snapshot=snapshot,
        )

        if verification.passed:
            run.retry_count = 0
        else:
            run.retry_count += 1

        self.db.update_step_verification(
            run_id=run.run_id,
            step_id=step_id,
            passed=verification.passed,
            checked_criteria=verification.checked_criteria,
            retry_count=run.retry_count,
        )

        if verification.learned_note and run.app_origin:
            self.db.save_app_memory(
                app_origin=run.app_origin,
                category="ui_note",
                key_name=f"{run.pending_action}:{run.pending_target or 'page'}",
                value_text=verification.learned_note,
            )

        await self._emit(
            session,
            VerificationStatusMessage(
                runId=run.run_id,
                stepId=step_id,
                passed=verification.passed,
                checkedCriteria=verification.checked_criteria,
                retryCount=run.retry_count,
            ),
        )

        run.pending_step_id = None

        if not verification.passed and run.retry_count >= self.settings.max_retries:
            if run.mode == "DETERMINISTIC" and run.queued_cases:
                await self._complete_run(
                    session,
                    run,
                    verdict="FAIL",
                    summary=(
                        f"Step {step_id} ({run.pending_action} {run.pending_target or ''}) failed after "
                        f"{self.settings.max_retries} retries: {verification.failure_reason}"
                    ),
                )
                return

            run.paused = True
            self.db.update_run(run.run_id, status="INTERVENTION_REQUIRED")
            await self._emit(
                session,
                RequestInterventionMessage(
                    runId=run.run_id,
                    stepId=step_id,
                    reason=f"Max retries ({self.settings.max_retries}) reached: {verification.failure_reason}",
                ),
            )
            return

        if run.step_counter >= self.settings.max_exploratory_steps:
            await self._complete_run(
                session,
                run,
                verdict="FAIL",
                summary=f"Stopped at max step limit ({self.settings.max_exploratory_steps}).",
            )
            return

        await self._plan_and_dispatch_next(session, run, snapshot)

    async def _plan_and_dispatch_next(
        self,
        session: WorkerSession,
        run: ActiveRunContext,
        snapshot: Optional[DomSnapshotPayload],
    ) -> None:
        if run.paused or run.aborted:
            return

        docs = [d for doc_id in session.doc_ids if (d := self.db.get_document(doc_id))]
        memories = self.db.get_app_memories(run.app_origin)
        steps = self.db.get_run_steps(run.run_id)

        proposal = await self.agents.plan_next_action(
            mode=run.mode,
            goal=run.goal,
            snapshot=snapshot,
            docs_context=docs,
            app_memories=memories,
            history_steps=steps,
            steering_notes=run.steering_notes,
            test_case=run.test_case,
        )

        if proposal.completed or not proposal.action:
            verdict: RunVerdict = "PASS" if proposal.goal_achieved else "FAIL"
            await self._complete_run(
                session,
                run,
                verdict=verdict,
                summary=proposal.summary or proposal.rationale or f"Run finished ({verdict}).",
            )
            return

        preflight = run_preflight_checks(proposal, snapshot)
        if not preflight.allowed:
            if preflight.requires_human:
                run.paused = True
                self.db.update_run(run.run_id, status="INTERVENTION_REQUIRED")
                await self._emit(
                    session,
                    RequestInterventionMessage(
                        runId=run.run_id,
                        reason=preflight.reason,
                    ),
                )
            else:
                await self._log(
                    session,
                    "WARN",
                    f"Pre-flight blocked action: {preflight.reason}",
                    run_id=run.run_id,
                )
                if run.mode == "DETERMINISTIC" and run.queued_cases:
                    await self._complete_run(
                        session,
                        run,
                        verdict="FAIL",
                        summary=f"Pre-flight blocked action: {preflight.reason}",
                    )
                else:
                    run.paused = True
                    await self._emit(
                        session,
                        RequestInterventionMessage(
                            runId=run.run_id,
                            reason=preflight.reason,
                        ),
                    )
            return

        run.step_counter += 1
        step_id = f"step-{run.step_counter}"
        run.pending_step_id = step_id
        run.pending_action = proposal.action
        run.pending_target = proposal.target
        run.pending_expected_change = proposal.expected_change or proposal.rationale

        self.db.record_proposed_step(
            run_id=run.run_id,
            step_id=step_id,
            step_index=run.step_counter,
            tab_index=proposal.tab_index,
            action=proposal.action,
            target=proposal.target,
            value=proposal.value,
            assert_op=proposal.assert_op,
            rationale=proposal.rationale,
            expected_change=run.pending_expected_change,
            retry_count=run.retry_count,
        )

        await self._emit(
            session,
            ExecuteActionMessage(
                runId=run.run_id,
                stepId=step_id,
                tabIndex=proposal.tab_index,
                action=proposal.action,
                target=proposal.target,
                value=proposal.value,
                assertOp=proposal.assert_op,
            ),
        )

    async def _handle_intervention_resumed(
        self, session: WorkerSession, resumed: InterventionResumedMessage
    ) -> None:
        run = session.active_run
        if not run or run.run_id != resumed.runId:
            return

        run.paused = False
        run.retry_count = 0
        run.pending_step_id = None
        if resumed.tabs:
            session.tabs = resumed.tabs
        if resumed.note:
            run.steering_notes.append(f"Human intervention note: {resumed.note}")

        snapshot = resumed.snapshot or session.snapshots.get(run.tab_index)
        if snapshot:
            session.snapshots[snapshot.tabIndex] = snapshot

        self.db.update_run(run.run_id, status="RUNNING")
        await self._log(
            session,
            "AGENT",
            f"Intervention resumed on {resumed.newUrl or 'active tab'}.",
            run_id=run.run_id,
        )
        await self._plan_and_dispatch_next(session, run, snapshot)

    async def _complete_run(
        self,
        session: WorkerSession,
        run: ActiveRunContext,
        *,
        verdict: RunVerdict,
        summary: str,
        trace_path: str = "",
    ) -> None:
        sheet_synced = False
        if run.test_case and self.sheets.is_configured:
            sheet_status = {
                "PASS": "Pass",
                "FAIL": "Fail",
                "INTERVENED": "Blocked",
                "ABORTED": "Blocked",
            }[verdict]
            try:
                await self.sheets.update_result(
                    row_number=run.test_case.rowNumber,
                    test_id=run.test_case.id,
                    sheet=run.sheet_tab,
                    actual_result=summary,
                    status=sheet_status,
                    severity="Major" if verdict == "FAIL" else "",
                    evidence=trace_path,
                )
                sheet_synced = True
            except Exception as exc:
                await self._log(
                    session,
                    "WARN",
                    f"Failed updating Test_Suite row {run.test_case.id}: {exc}",
                    run_id=run.run_id,
                )

        self.db.update_run(
            run.run_id,
            status="COMPLETED",
            verdict=verdict,
            trace_path=trace_path or None,
            sheet_synced=sheet_synced,
            summary=summary,
        )

        session.last_run_id = run.run_id
        queued = list(run.queued_cases)
        session.active_run = None

        await self._emit(
            session,
            RunCompleteMessage(
                runId=run.run_id,
                verdict=verdict,
                sheetSynced=sheet_synced,
                summary=summary,
            ),
        )

        if queued and verdict != "ABORTED":
            next_case = queued[0]
            await self._start_run(
                session=session,
                mode="DETERMINISTIC",
                goal=self._build_sheet_case_goal(next_case),
                tab_index=0,
                snapshot=None,
                test_case=next_case,
                queued_cases=queued[1:],
                sheet_tab=next_case.sheetTab or run.sheet_tab,
            )

    async def _compile_and_save_case(
        self, session: WorkerSession, run_id: str, sheet: Optional[str] = None
    ) -> None:
        run_record = self.db.get_run(run_id)
        if not run_record:
            await self._log(session, "WARN", f"Run '{run_id}' not found in nebula_qa.db.")
            return

        compiled = await self.agents.compile_test_case(
            goal=run_record.get("goal") or "",
            steps=run_record.get("steps") or [],
            summary=run_record.get("summary") or "",
        )

        case_payload: Dict[str, Any] = {
            "featureModule": compiled.featureModule,
            "testDescription": compiled.testDescription,
            "preCondition": compiled.preCondition,
            "stepsToReproduce": compiled.stepsToReproduce,
            "testData": compiled.testData,
            "expectedResult": compiled.expectedResult,
            "actualResult": run_record.get("summary") or "",
            "status": "Pass" if run_record.get("verdict") == "PASS" else "Not Tested",
            "severity": compiled.severity,
            "recommendation": compiled.recommendation,
            "evidence": run_record.get("trace_path") or "",
        }

        target_tab = sheet or run_record.get("sheet_tab") or session.active_sheet_tab
        if self.sheets.is_configured:
            result = await self.sheets.add_case(case_payload, sheet=target_tab)
            await self._log(
                session,
                "INFO",
                f"Compiled & appended test case {result.get('id', '')} (row {result.get('rowNumber', '?')}) to '{target_tab or 'Test_Suite'}'.",
                run_id=run_id,
            )
        else:
            await self._log(
                session,
                "WARN",
                f"Compiled test case '{compiled.testDescription}' (sheet sync skipped: QA_SHEET_WEBAPP_URL not set).",
                run_id=run_id,
            )
