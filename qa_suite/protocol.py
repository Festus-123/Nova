"""
Shared JSON message schemas matching `qa-worker/app/types/protocol.ts` and `example.code.gs`.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

TestMode = Literal["DETERMINISTIC", "EXPLORATORY"]
RunVerdict = Literal["PASS", "FAIL", "INTERVENED", "ABORTED"]
SheetTestStatus = Literal["Not Tested", "Pass", "Fail", "Blocked"]
SheetSeverity = Literal["Critical", "Major", "Minor", "Trivial", ""]
ActionType = Literal[
    "click", "fill", "goto", "new_tab", "switch_tab", "assert", "press", "wait"
]
AssertOperator = Literal[
    "visible", "hidden", "contains", "equals", "url_equals", "url_contains", "count"
]
LogLevel = Literal["INFO", "AGENT", "WARN", "ERROR"]


class TabInfo(BaseModel):
    tabIndex: int
    pageId: str
    title: str = ""
    url: str = ""
    active: Optional[bool] = None


class InteractiveElementRef(BaseModel):
    ref: str
    role: str
    name: str = ""
    selector: str
    tag: str
    type: Optional[str] = None
    redacted: Optional[bool] = None


class DomSnapshotPayload(BaseModel):
    tabIndex: int = 0
    pageId: str = "tab-1"
    url: str = ""
    title: str = ""
    a11yTree: str = ""
    elements: List[InteractiveElementRef] = Field(default_factory=list)
    screenshotB64: Optional[str] = None
    capturedAt: Optional[str] = None


class SheetTestCase(BaseModel):
    rowNumber: Optional[int] = None
    sheetTab: Optional[str] = None
    id: str = ""
    featureModule: str = ""
    testDescription: str = ""
    preCondition: str = ""
    stepsToReproduce: str = ""
    testData: str = ""
    expectedResult: str = ""
    actualResult: str = ""
    status: str = "Not Tested"
    severity: str = ""
    recommendation: str = ""
    evidence: str = ""


class DocUrlRequest(BaseModel):
    url: str
    title: Optional[str] = None
    appOrigin: Optional[str] = None


class DocIngestResponse(BaseModel):
    docId: str
    title: str
    summary: str
    rules: List[str] = Field(default_factory=list)
    edgeCases: List[str] = Field(default_factory=list)
    exploratoryGoals: List[str] = Field(default_factory=list)


# ============================================================
# Worker -> Nebula Messages
# ============================================================


class WorkerReadyMessage(BaseModel):
    type: Literal["WORKER_READY"] = "WORKER_READY"
    workerId: str = "local-qa-worker"
    tabs: List[TabInfo] = Field(default_factory=list)


class DomSnapshotMessage(BaseModel):
    type: Literal["DOM_SNAPSHOT"] = "DOM_SNAPSHOT"
    runId: str
    stepId: Optional[str] = None
    tabIndex: int = 0
    url: str = ""
    title: str = ""
    a11yTree: str = ""
    elements: List[InteractiveElementRef] = Field(default_factory=list)
    screenshotB64: Optional[str] = None


class UserCommandMessage(BaseModel):
    type: Literal["USER_COMMAND"] = "USER_COMMAND"
    command: str
    runId: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class InterventionResumedMessage(BaseModel):
    type: Literal["INTERVENTION_RESUMED"] = "INTERVENTION_RESUMED"
    runId: str
    note: str = ""
    newUrl: str = ""
    tabs: List[TabInfo] = Field(default_factory=list)
    snapshot: Optional[DomSnapshotPayload] = None


class StepResultMessage(BaseModel):
    type: Literal["STEP_RESULT"] = "STEP_RESULT"
    runId: str
    stepId: str
    tabIndex: int = 0
    status: Literal["SUCCESS", "ERROR"]
    detail: str = ""
    url: str = ""
    tracePath: Optional[str] = None


class PingMessage(BaseModel):
    type: Literal["PING"] = "PING"
    ts: int = 0


# ============================================================
# Nebula -> Worker Messages
# ============================================================


class RunStartedMessage(BaseModel):
    type: Literal["RUN_STARTED"] = "RUN_STARTED"
    runId: str
    testId: Optional[str] = None
    mode: TestMode
    goal: Optional[str] = None


class ExecuteActionMessage(BaseModel):
    type: Literal["EXECUTE_ACTION"] = "EXECUTE_ACTION"
    runId: str
    stepId: str
    tabIndex: int = 0
    action: ActionType
    target: Optional[str] = None
    value: Optional[str] = None
    assertOp: Optional[AssertOperator] = None


class VerificationStatusMessage(BaseModel):
    type: Literal["VERIFICATION_STATUS"] = "VERIFICATION_STATUS"
    runId: str
    stepId: Optional[str] = None
    passed: bool
    checkedCriteria: str
    retryCount: int = 0


class RequestInterventionMessage(BaseModel):
    type: Literal["REQUEST_INTERVENTION"] = "REQUEST_INTERVENTION"
    runId: str
    stepId: Optional[str] = None
    reason: str


class LogStreamMessage(BaseModel):
    type: Literal["LOG_STREAM"] = "LOG_STREAM"
    runId: Optional[str] = None
    level: LogLevel = "INFO"
    message: str


class RunCompleteMessage(BaseModel):
    type: Literal["RUN_COMPLETE"] = "RUN_COMPLETE"
    runId: str
    verdict: RunVerdict
    sheetSynced: bool = False
    summary: Optional[str] = None


class PongMessage(BaseModel):
    type: Literal["PONG"] = "PONG"
    ts: int = 0
