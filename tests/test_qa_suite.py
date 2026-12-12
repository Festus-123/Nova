"""Offline tests for Nebula's isolated QA Suite (`qa_suite/`)."""

import asyncio
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pytest

from qa_suite.agents import (
    CompiledTestCaseOutput,
    DocIngestionOutput,
    PlannedActionOutput,
    VerificationOutput,
    run_preflight_checks,
)
from qa_suite.config import QASettings
from qa_suite.db import QADatabase
from qa_suite.orchestrator import QAOrchestrator
from qa_suite.protocol import DomSnapshotPayload, InteractiveElementRef, SheetTestCase
from qa_suite.sheets_client import NebulaSheetsClient, SheetsClientError


class ScriptedQAAgents:
    """Deterministic test double for QAAgentSuite (zero real LLM calls)."""

    def __init__(self, steps_before_done: int = 1):
        self.steps_before_done = steps_before_done
        self.plan_calls = 0

    async def ingest_document(self, title: str, text: str) -> DocIngestionOutput:
        return DocIngestionOutput(
            summary=f"Extracted summary for {title}",
            rules=["Users must enter valid email and password."],
            edge_cases=["Empty password shows inline error."],
            exploratory_goals=["Verify login form validation"],
        )

    async def plan_next_action(self, **kwargs) -> PlannedActionOutput:
        self.plan_calls += 1
        if self.plan_calls <= self.steps_before_done:
            return PlannedActionOutput(
                completed=False,
                action="click",
                tab_index=0,
                target="e1",
                rationale="Click login button",
                expected_change="Login form submits",
                confidence="high",
            )
        return PlannedActionOutput(
            completed=True,
            goal_achieved=True,
            summary="Login flow verified successfully.",
        )

    async def verify_step(self, **kwargs) -> VerificationOutput:
        if kwargs.get("exec_status") == "ERROR":
            return VerificationOutput(
                passed=False,
                checked_criteria=kwargs.get("expected_change") or "step",
                failure_reason=kwargs.get("exec_detail") or "error",
            )
        return VerificationOutput(
            passed=True,
            checked_criteria=kwargs.get("expected_change") or "UI updated",
            learned_note="Login button [e1] submits reliably",
        )

    async def compile_test_case(self, **kwargs) -> CompiledTestCaseOutput:
        return CompiledTestCaseOutput(
            featureModule="Authentication",
            testDescription="Verify login submission",
            preCondition="User is on /login",
            stepsToReproduce="1. Click login button [e1]",
            testData="standard test account",
            expectedResult="User reaches dashboard",
            severity="",
            recommendation="",
        )


class ScriptedSheetsClient(NebulaSheetsClient):
    def __init__(self):
        super().__init__(webapp_url="https://script.google.com/macros/s/demo/exec", token="secret")
        self.added_cases: List[Dict[str, Any]] = []
        self.updated_results: List[Dict[str, Any]] = []

    async def list_sheet_tabs(self) -> List[str]:
        return ["Test_Suite", "Smoke_Tests"]

    async def fetch_test_cases(
        self, *, all_rows: bool = False, module=None, sheet: str | None = None
    ):
        return [
            SheetTestCase(
                rowNumber=2,
                sheetTab=sheet or "Test_Suite",
                id="TC_001",
                featureModule="Auth",
                testDescription="Login test",
                stepsToReproduce="Click login",
                expectedResult="Dashboard loads",
                status="Not Tested",
            )
        ]

    async def update_result(self, **kwargs):
        self.updated_results.append(kwargs)
        return {"status": "ok", "rowNumber": kwargs.get("row_number", 2)}

    async def add_case(self, case_data: Dict[str, Any], *, sheet: str | None = None):
        self.added_cases.append({"sheet": sheet, "data": case_data})
        return {"status": "ok", "id": "TC_002", "rowNumber": 3, "sheet": sheet or "Test_Suite"}


def test_qa_db_is_isolated_from_user_memory_and_history(tmp_path: Path):
    from history import get_conversation_history
    from memory import get_memories

    user = f"qa_isolation_{uuid.uuid4().hex[:6]}"
    qa_db = QADatabase(db_path=tmp_path / "nebula_qa.db")
    qa_db.save_document(
        doc_id="doc-1",
        title="Auth PRD",
        source="upload:auth.md",
        app_origin="https://app.example.com",
        summary="Auth rules",
        rules=["Rule 1"],
        edge_cases=["Edge 1"],
        exploratory_goals=["Goal 1"],
        raw_excerpt="Rule 1",
    )
    qa_db.save_app_memory(
        app_origin="https://app.example.com",
        category="ui_note",
        key_name="click:e1",
        value_text="Submit button triggers OAuth redirect",
    )

    assert qa_db.get_document("doc-1") is not None
    assert len(qa_db.get_app_memories("https://app.example.com")) == 1
    assert get_memories(user_id=user) == []
    assert get_conversation_history(user_id=user, session_id="default") == []


def test_preflight_blocks_destructive_2fa_and_missing_refs():
    snap = DomSnapshotPayload(
        tabIndex=0,
        url="https://app.example.com/settings",
        a11yTree='- button "Delete Account" [ref=e1]',
        elements=[
            InteractiveElementRef(
                ref="e1",
                role="button",
                name="Delete Account",
                selector="#delete-btn",
                tag="button",
            )
        ],
    )

    destructive = run_preflight_checks(
        PlannedActionOutput(action="click", target="e1", rationale="Delete user account"),
        snap,
    )
    assert not destructive.allowed
    assert destructive.requires_human
    assert destructive.reason == "DESTRUCTIVE_ACTION"

    missing_ref = run_preflight_checks(
        PlannedActionOutput(action="click", target="e99", rationale="Click missing button"),
        snap,
    )
    assert not missing_ref.allowed
    assert "e99" in missing_ref.reason

    captcha_snap = DomSnapshotPayload(
        tabIndex=0,
        url="https://app.example.com/login",
        a11yTree="Please verify you are human (reCAPTCHA)",
        elements=[
            InteractiveElementRef(ref="e2", role="button", name="Continue", selector="#go", tag="button")
        ],
    )
    captcha_gate = run_preflight_checks(
        PlannedActionOutput(action="click", target="e2", rationale="Click Continue"),
        captcha_snap,
    )
    assert not captcha_gate.allowed
    assert captcha_gate.requires_human


def test_sheets_client_parses_example_code_gs_payload(monkeypatch):
    import httpx

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "count": 1,
                    "testCases": [
                        {
                            "rowNumber": 2,
                            "id": "HB_001",
                            "featureModule": "Auth",
                            "testDescription": "Login",
                            "status": "Not Tested",
                        }
                    ],
                },
            )
        return httpx.Response(200, json={"error": "Unauthorized"})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def fake_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)

    async def _run():
        client = NebulaSheetsClient(
            webapp_url="https://script.google.com/macros/s/demo/exec",
            token="secret-123",
        )
        cases = await client.fetch_test_cases(module="Auth", sheet="Smoke_Tests")
        assert len(cases) == 1
        assert cases[0].id == "HB_001"
        assert cases[0].sheetTab == "Smoke_Tests"
        assert "token=secret-123" in captured["url"]
        assert "sheet=Smoke_Tests" in captured["url"]

        with pytest.raises(SheetsClientError, match="Unauthorized"):
            await client.add_case({"featureModule": "Auth"}, sheet="Smoke_Tests")

    asyncio.run(_run())


def test_qa_docs_auth_and_websocket_exploratory_flow(client, monkeypatch, tmp_path: Path):
    import qa_suite.router as qa_router_mod
    from tests.conftest import API_KEY

    orchestrator = QAOrchestrator(
        db=QADatabase(db_path=tmp_path / "nebula_qa.db"),
        agents=ScriptedQAAgents(steps_before_done=1),
        sheets=ScriptedSheetsClient(),
        settings=QASettings(db_path=tmp_path / "nebula_qa.db"),
    )
    monkeypatch.setattr(qa_router_mod, "_orchestrator", orchestrator)

    # 1. Auth enforced on /qa/docs
    unauth = client.post("/qa/docs", json={"url": "https://example.com/prd.md"})
    assert unauth.status_code == 401

    # 2. Upload local markdown PRD
    upload = client.post(
        "/qa/docs",
        headers={"Authorization": f"Bearer {API_KEY}"},
        files={"file": ("auth_spec.md", b"# Auth Spec\nUsers log in with email.", "text/markdown")},
    )
    assert upload.status_code == 200
    doc_id = upload.json()["docId"]
    assert upload.json()["title"] == "auth_spec.md"

    # 3. WebSocket flow: PING -> WORKER_READY -> /doc -> /explore -> step -> verify -> complete -> /save-case
    with client.websocket_connect(
        f"/qa-worker?workerId=test-worker&token={API_KEY}"
    ) as ws:
        ws.send_json({"type": "PING", "ts": 12345})
        assert ws.receive_json() == {"type": "PONG", "ts": 12345}

        ws.send_json(
            {
                "type": "WORKER_READY",
                "workerId": "test-worker",
                "tabs": [{"tabIndex": 0, "pageId": "tab-1", "title": "Login", "url": "https://app.test/login"}],
            }
        )
        ready_log = ws.receive_json()
        assert ready_log["type"] == "LOG_STREAM"

        ws.send_json({"type": "USER_COMMAND", "command": "/doc", "payload": {"docId": doc_id}})
        doc_log = ws.receive_json()
        assert doc_id in doc_log["message"]

        ws.send_json(
            {
                "type": "USER_COMMAND",
                "command": "/explore",
                "payload": {
                    "goal": "Verify login button",
                    "tabIndex": 0,
                    "snapshot": {
                        "tabIndex": 0,
                        "pageId": "tab-1",
                        "url": "https://app.test/login",
                        "title": "Login",
                        "a11yTree": '- button "Login" [ref=e1]',
                        "elements": [
                            {"ref": "e1", "role": "button", "name": "Login", "selector": "#login", "tag": "button"}
                        ],
                    },
                },
            }
        )

        run_started = ws.receive_json()
        assert run_started["type"] == "RUN_STARTED"
        run_id = run_started["runId"]

        execute_msg = ws.receive_json()
        assert execute_msg["type"] == "EXECUTE_ACTION"
        assert execute_msg["action"] == "click"
        step_id = execute_msg["stepId"]

        ws.send_json(
            {
                "type": "STEP_RESULT",
                "runId": run_id,
                "stepId": step_id,
                "tabIndex": 0,
                "status": "SUCCESS",
                "detail": "Clicked e1",
                "url": "https://app.test/dashboard",
            }
        )
        ws.send_json(
            {
                "type": "DOM_SNAPSHOT",
                "runId": run_id,
                "stepId": step_id,
                "tabIndex": 0,
                "url": "https://app.test/dashboard",
                "title": "Dashboard",
                "a11yTree": '- heading "Welcome"',
                "elements": [],
            }
        )

        verif = ws.receive_json()
        assert verif["type"] == "VERIFICATION_STATUS"
        assert verif["passed"] is True

        complete = ws.receive_json()
        assert complete["type"] == "RUN_COMPLETE"
        assert complete["verdict"] == "PASS"

        ws.send_json(
            {
                "type": "USER_COMMAND",
                "command": "/sheet",
                "payload": {"subcommand": "tabs"},
            }
        )
        tabs_log = ws.receive_json()
        assert "Smoke_Tests" in tabs_log["message"]

        ws.send_json(
            {
                "type": "USER_COMMAND",
                "command": "/sheet",
                "payload": {"subcommand": "use", "tab": "Smoke_Tests"},
            }
        )
        use_log = ws.receive_json()
        assert "Smoke_Tests" in use_log["message"]

        # Save compiled test case to active sheet tab (Smoke_Tests)
        ws.send_json({"type": "USER_COMMAND", "command": "/save-case", "runId": run_id, "payload": {}})
        saved_log = ws.receive_json()
        assert "TC_002" in saved_log["message"]
        assert "Smoke_Tests" in saved_log["message"]
        assert orchestrator.sheets.added_cases[-1]["sheet"] == "Smoke_Tests"

    # Confirm learned app memory persisted in isolated nebula_qa.db
    mem_resp = client.get(
        "/qa/memory?app_origin=https://app.test",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    assert mem_resp.status_code == 200
    assert len(mem_resp.json()["memories"]) >= 1


def test_qa_docs_rejects_spreadsheet_url_and_ws_survives_errors(client, monkeypatch, tmp_path: Path):
    import qa_suite.router as qa_router_mod
    from tests.conftest import API_KEY

    class BrokenSheetsClient(ScriptedSheetsClient):
        async def fetch_test_cases(self, *, all_rows: bool = False, module=None, sheet=None):
            raise SheetsClientError("Sheets doGet error: Unauthorized")

    orchestrator = QAOrchestrator(
        db=QADatabase(db_path=tmp_path / "nebula_qa.db"),
        agents=ScriptedQAAgents(steps_before_done=1),
        sheets=BrokenSheetsClient(),
        settings=QASettings(db_path=tmp_path / "nebula_qa.db"),
    )
    monkeypatch.setattr(qa_router_mod, "_orchestrator", orchestrator)

    bad_doc = client.post(
        "/qa/docs",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"url": "https://docs.google.com/spreadsheets/d/abc123/edit"},
    )
    assert bad_doc.status_code == 422
    assert "/sheet sync" in bad_doc.json()["detail"]

    with client.websocket_connect(f"/qa-worker?workerId=err-worker&token={API_KEY}") as ws:
        ws.send_json({"type": "USER_COMMAND", "command": "/run", "payload": {"target": "all"}})
        err_log = ws.receive_json()
        assert err_log["type"] == "LOG_STREAM"
        assert err_log["level"] == "ERROR"
        assert "Unauthorized" in err_log["message"]

        # Connection must remain alive after the error
        ws.send_json({"type": "PING", "ts": 99})
        assert ws.receive_json() == {"type": "PONG", "ts": 99}


def test_qa_agents_fall_back_when_first_model_has_no_upstream(monkeypatch):
    from qa_suite.agents import QAAgentSuite

    QAAgentSuite._working_model = None
    tried: List[str] = []

    class FakeStructured:
        def __init__(self, model_name: str):
            self.model_name = model_name

        async def ainvoke(self, messages):
            if self.model_name == "bad-model":
                raise RuntimeError("Error code: 503 - No valid upstream service")
            return DocIngestionOutput(
                summary="Fallback model succeeded",
                rules=["Rule A"],
                edge_cases=[],
                exploratory_goals=[],
            )

    class FakeLLM:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def with_structured_output(self, schema):
            return FakeStructured(self.model_name)

    settings = QASettings(model_name="bad-model", candidate_models=["bad-model", "claude-sonnet-5-5"])
    suite = QAAgentSuite(settings=settings)
    monkeypatch.setattr(suite, "_build_llm", lambda name: tried.append(name) or FakeLLM(name))

    out = asyncio.run(suite.ingest_document("Spec", "Some spec text"))
    assert tried == ["bad-model", "claude-sonnet-5-5"]
    assert out.summary == "Fallback model succeeded"
    assert QAAgentSuite._working_model == "claude-sonnet-5-5"
    QAAgentSuite._working_model = None


def test_run_all_executes_multiple_sheet_cases_sequentially(client, monkeypatch, tmp_path: Path):
    import qa_suite.router as qa_router_mod
    from tests.conftest import API_KEY

    class MultiCaseSheetsClient(ScriptedSheetsClient):
        async def fetch_test_cases(self, *, all_rows: bool = False, module=None, sheet=None):
            return [
                SheetTestCase(
                    rowNumber=2,
                    sheetTab="Test_Suite",
                    id="TC_001",
                    featureModule="Auth",
                    testDescription="Login pass",
                    stepsToReproduce="1. Click login",
                    expectedResult="Dashboard loads",
                    status="Not Tested",
                ),
                SheetTestCase(
                    rowNumber=3,
                    sheetTab="Test_Suite",
                    id="TC_002",
                    featureModule="Settings",
                    testDescription="Open profile",
                    stepsToReproduce="1. Click profile",
                    expectedResult="Profile loads",
                    status="Not Tested",
                ),
            ]

    class TwoCaseAgents(ScriptedQAAgents):
        async def plan_next_action(self, **kwargs) -> PlannedActionOutput:
            tc = kwargs.get("test_case")
            history = kwargs.get("history_steps") or []
            if not history:
                return PlannedActionOutput(
                    completed=False,
                    action="click",
                    tab_index=0,
                    target="e1",
                    rationale=f"Execute {tc.id}",
                    expected_change="Page advances",
                )
            return PlannedActionOutput(
                completed=True,
                goal_achieved=(tc.id == "TC_001"),
                summary=f"Observed result for {tc.id}",
            )

    sheets = MultiCaseSheetsClient()
    orchestrator = QAOrchestrator(
        db=QADatabase(db_path=tmp_path / "nebula_qa.db"),
        agents=TwoCaseAgents(),
        sheets=sheets,
        settings=QASettings(db_path=tmp_path / "nebula_qa.db"),
    )
    monkeypatch.setattr(qa_router_mod, "_orchestrator", orchestrator)

    with client.websocket_connect(f"/qa-worker?workerId=batch-worker&token={API_KEY}") as ws:
        ws.send_json({"type": "USER_COMMAND", "command": "/run", "payload": {"target": "all"}})

        sync_log = ws.receive_json()
        assert "Synced 2 case(s)" in sync_log["message"]

        for expected_id, expected_verdict in [("TC_001", "PASS"), ("TC_002", "FAIL")]:
            started = ws.receive_json()
            assert started["type"] == "RUN_STARTED"
            assert started["testId"] == expected_id
            run_id = started["runId"]

            # Worker sends initial DOM_SNAPSHOT on RUN_STARTED
            ws.send_json(
                {
                    "type": "DOM_SNAPSHOT",
                    "runId": run_id,
                    "tabIndex": 0,
                    "url": "https://app.test/",
                    "title": "App",
                    "a11yTree": '- button "Go" [ref=e1]',
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "Go", "selector": "#go", "tag": "button"}
                    ],
                }
            )
            exec_msg = ws.receive_json()
            assert exec_msg["type"] == "EXECUTE_ACTION"

            ws.send_json(
                {
                    "type": "STEP_RESULT",
                    "runId": run_id,
                    "stepId": exec_msg["stepId"],
                    "tabIndex": 0,
                    "status": "SUCCESS",
                    "detail": "Clicked e1",
                    "url": "https://app.test/next",
                }
            )
            ws.send_json(
                {
                    "type": "DOM_SNAPSHOT",
                    "runId": run_id,
                    "stepId": exec_msg["stepId"],
                    "tabIndex": 0,
                    "url": "https://app.test/next",
                    "title": "Next",
                    "a11yTree": '- heading "Next"',
                    "elements": [],
                }
            )
            verif = ws.receive_json()
            assert verif["type"] == "VERIFICATION_STATUS"

            complete = ws.receive_json()
            assert complete["type"] == "RUN_COMPLETE"
            assert complete["verdict"] == expected_verdict

    assert [u["test_id"] for u in sheets.updated_results] == ["TC_001", "TC_002"]
    assert [u["status"] for u in sheets.updated_results] == ["Pass", "Fail"]
