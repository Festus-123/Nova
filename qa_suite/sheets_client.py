"""
Async Google Apps Script Web App client matching `example.code.gs`.
"""

from typing import Any, Dict, List, Optional
import httpx

from .config import QA_SETTINGS
from .protocol import SheetTestCase


class SheetsClientError(RuntimeError):
    """Raised when Google Apps Script returns an HTTP or script-level error."""


class NebulaSheetsClient:
    """Async client for the `Test_Suite` Google Apps Script Web App (`doGet` / `doPost`)."""

    def __init__(
        self,
        webapp_url: Optional[str] = None,
        token: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.webapp_url = (webapp_url if webapp_url is not None else QA_SETTINGS.sheet_webapp_url).strip()
        self.token = (token if token is not None else QA_SETTINGS.sheet_token).strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.webapp_url)

    def _ensure_configured(self) -> None:
        if not self.webapp_url:
            raise SheetsClientError("QA_SHEET_WEBAPP_URL is not configured on Nebula.")

    @staticmethod
    def _validate_payload(response: httpx.Response, label: str) -> Dict[str, Any]:
        if response.status_code >= 400:
            raise SheetsClientError(f"Sheets {label} failed ({response.status_code})")
        try:
            payload = response.json()
        except Exception as exc:
            raise SheetsClientError(f"Sheets {label} returned non-JSON response") from exc
        if isinstance(payload, dict) and payload.get("error"):
            raise SheetsClientError(f"Sheets {label} error: {payload['error']}")
        return payload if isinstance(payload, dict) else {"data": payload}

    async def list_sheet_tabs(self) -> List[str]:
        self._ensure_configured()
        params: Dict[str, str] = {"action": "list_tabs"}
        if self.token:
            params["token"] = self.token

        async with httpx.AsyncClient(follow_redirects=True, timeout=self.timeout) as client:
            resp = await client.get(self.webapp_url, params=params)
        payload = self._validate_payload(resp, "doGet(list_tabs)")
        return [str(t) for t in (payload.get("tabs") or [])]

    async def fetch_test_cases(
        self,
        *,
        all_rows: bool = False,
        module: Optional[str] = None,
        sheet: Optional[str] = None,
    ) -> List[SheetTestCase]:
        self._ensure_configured()
        params: Dict[str, str] = {}
        if self.token:
            params["token"] = self.token
        if sheet:
            params["sheet"] = sheet.strip()
        if all_rows:
            params["all"] = "true"
        if module:
            params["module"] = module

        async with httpx.AsyncClient(follow_redirects=True, timeout=self.timeout) as client:
            resp = await client.get(self.webapp_url, params=params)
        payload = self._validate_payload(resp, "doGet")
        raw_cases = payload.get("testCases") or []
        resolved_tab = payload.get("sheet") or sheet
        cases = []
        for item in raw_cases:
            case = SheetTestCase.model_validate(item)
            if not case.sheetTab and resolved_tab:
                case.sheetTab = str(resolved_tab)
            cases.append(case)
        return cases

    async def update_result(
        self,
        *,
        row_number: Optional[int] = None,
        test_id: Optional[str] = None,
        sheet: Optional[str] = None,
        actual_result: Optional[str] = None,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        recommendation: Optional[str] = None,
        evidence: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._ensure_configured()
        if not row_number and not test_id:
            raise SheetsClientError("update_result requires row_number or test_id")

        data: Dict[str, Any] = {}
        if actual_result is not None:
            data["actualResult"] = actual_result
        if status is not None:
            data["status"] = status
        if severity is not None:
            data["severity"] = severity
        if recommendation is not None:
            data["recommendation"] = recommendation
        if evidence is not None:
            data["evidence"] = evidence

        body: Dict[str, Any] = {
            "action": "update_result",
            "data": data,
        }
        if sheet:
            body["sheet"] = sheet.strip()
        if self.token:
            body["token"] = self.token
        if row_number:
            body["rowNumber"] = row_number
        if test_id:
            body["id"] = test_id

        async with httpx.AsyncClient(follow_redirects=True, timeout=self.timeout) as client:
            resp = await client.post(self.webapp_url, json=body)
        return self._validate_payload(resp, "doPost(update_result)")

    async def add_case(
        self, case_data: Dict[str, Any], *, sheet: Optional[str] = None
    ) -> Dict[str, Any]:
        self._ensure_configured()
        body: Dict[str, Any] = {
            "action": "add_case",
            "data": case_data,
        }
        if sheet:
            body["sheet"] = sheet.strip()
        if self.token:
            body["token"] = self.token

        async with httpx.AsyncClient(follow_redirects=True, timeout=self.timeout) as client:
            resp = await client.post(self.webapp_url, json=body)
        return self._validate_payload(resp, "doPost(add_case)")
