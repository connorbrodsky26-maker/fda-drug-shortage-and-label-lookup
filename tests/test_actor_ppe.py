"""End-to-end Pay-Per-Event (PPE) subprocess and orchestrator tests (100% offline)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest

from src.main import PPE_EVENT_NAME, execute_drug_lookup, main as actor_main
from src.models import ActorInput, DrugIntelligenceRecord, RunSummary
from src.utils import create_http_client
from tests.conftest import load_json_fixture

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FixtureOpenFDAServer:
    """Offline localhost HTTP server returning realistic openFDA shortage and label JSON fixtures."""

    def __init__(self) -> None:
        shortages_fixture = load_json_fixture("fda_shortages.json")
        labels_fixture = load_json_fixture("fda_labels.json")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/drug/shortages.json":
                    if "nomatchdrug" in parsed.query.lower():
                        self._send_json(
                            404,
                            {"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
                        )
                        return
                    if "search=" not in parsed.query.lower():
                        self._send_json(200, {"meta": {"last_updated": "2026-12-02"}, "results": []})
                        return
                    self._send_json(200, shortages_fixture)
                    return

                if parsed.path == "/drug/label.json":
                    if "nomatchdrug" in parsed.query.lower():
                        self._send_json(
                            404,
                            {"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
                        )
                        return
                    if "search=" not in parsed.query.lower():
                        self._send_json(200, {"meta": {"last_updated": "2026-12-02"}, "results": []})
                        return
                    self._send_json(200, labels_fixture)
                    return

                self._send_json(404, {"error": "unknown route"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture(scope="module")
def mock_openfda_server() -> Any:
    server = _FixtureOpenFDAServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _run_actor_subprocess(
    run_dir: Path,
    server: _FixtureOpenFDAServer,
    actor_input: dict[str, Any],
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    kv_dir = run_dir / "storage" / "key_value_stores" / "default"
    kv_dir.mkdir(parents=True, exist_ok=True)
    (kv_dir / "INPUT.json").write_text(json.dumps(actor_input), encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(PROJECT_ROOT),
            "APIFY_LOCAL_STORAGE_DIR": str(run_dir / "storage"),
            "ACTOR_TEST_PAY_PER_EVENT": "true",
            "FDA_DRUG_LOOKUP_BASE_URL": server.base_url,
        }
    )
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src" / "main.py")],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _read_dataset_items(dataset_dir: Path) -> list[dict[str, Any]]:
    if not dataset_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for file_path in sorted(dataset_dir.glob("*.json")):
        if file_path.name == "__metadata__.json":
            continue
        items.append(json.loads(file_path.read_text(encoding="utf-8")))
    return items


def _read_kv_json(kv_dir: Path, key: str) -> dict[str, Any]:
    for candidate in (kv_dir / key, kv_dir / f"{key}.json"):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"KV key {key!r} not found in {kv_dir}")


class TestActorPPESubprocess:
    def test_e2e_ppe_dataset_and_charging_log_for_both_mode(
        self, tmp_path: Path, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        run_dir = tmp_path / "run_both"
        result = _run_actor_subprocess(
            run_dir,
            mock_openfda_server,
            {
                "drug_query": "Adderall",
                "mode": "both",
                "shortage_status": "all",
                "limit": 10,
            },
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"

        dataset_items = _read_dataset_items(run_dir / "storage" / "datasets" / "default")
        assert len(dataset_items) == 2  # 1 Current SHORTAGE + 1 boxed-warning LABEL for Adderall
        validated = [DrugIntelligenceRecord.model_validate(item) for item in dataset_items]
        assert validated[0].record_type == "SHORTAGE"
        assert validated[0].shortage_status == "Current"
        assert validated[1].record_type == "LABEL"
        assert validated[1].boxed_warning is not None

        charging_items = _read_dataset_items(run_dir / "storage" / "datasets" / "charging-log")
        drug_events = [e for e in charging_items if e.get("event_name") == PPE_EVENT_NAME]
        assert len(drug_events) == len(dataset_items)
        for entry in drug_events:
            assert entry["event_name"] == PPE_EVENT_NAME
            assert entry["charged_count"] == 1

        kv_dir = run_dir / "storage" / "key_value_stores" / "default"
        summary = RunSummary.model_validate(_read_kv_json(kv_dir, "OUTPUT"))
        assert summary.drug_query == "Adderall"
        assert summary.records_returned == 2
        assert summary.records_charged == 2
        assert summary.charge_limit_reached is False
        assert summary.dataset_last_updated == {
            "FDA_SHORTAGES": "2026-12-02",
            "FDA_LABELS": "2026-12-02",
        }
        assert len(summary.diagnostics) == 2

    def test_e2e_zero_result_run_preserves_dataset_last_updated_in_output(
        self, tmp_path: Path, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        run_dir = tmp_path / "run_empty"
        result = _run_actor_subprocess(
            run_dir,
            mock_openfda_server,
            {"drug_query": "nomatchdrug", "mode": "both", "limit": 5},
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}"
        assert _read_dataset_items(run_dir / "storage" / "datasets" / "default") == []
        summary = RunSummary.model_validate(
            _read_kv_json(run_dir / "storage" / "key_value_stores" / "default", "OUTPUT")
        )
        assert summary.records_returned == 0
        assert summary.records_charged == 0
        assert summary.dataset_last_updated == {
            "FDA_SHORTAGES": "2026-12-02",
            "FDA_LABELS": "2026-12-02",
        }
        assert all(d.dataset_last_updated == "2026-12-02" for d in summary.diagnostics)

    def test_e2e_ppe_charge_limit_enforced_by_usd_cap(
        self, tmp_path: Path, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        # Query "Adderall" produces 2 records.
        # In Apify SDK local PPE test mode, each pushed item logs $1 synthetic dataset-item + $1 drug-record = $2/item.
        # Setting ACTOR_MAX_TOTAL_CHARGE_USD=2 caps execution cleanly at 1 record out of 2.
        run_dir = tmp_path / "run_capped_usd"
        result = _run_actor_subprocess(
            run_dir,
            mock_openfda_server,
            {
                "drug_query": "Adderall",
                "mode": "both",
                "limit": 10,
            },
            extra_env={"ACTOR_MAX_TOTAL_CHARGE_USD": "2"},
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}"

        dataset_items = _read_dataset_items(run_dir / "storage" / "datasets" / "default")
        charging_items = _read_dataset_items(run_dir / "storage" / "datasets" / "charging-log")
        drug_events = [e for e in charging_items if e.get("event_name") == PPE_EVENT_NAME]
        assert len(dataset_items) == 1
        assert len(drug_events) == 1

        summary = RunSummary.model_validate(
            _read_kv_json(run_dir / "storage" / "key_value_stores" / "default", "OUTPUT")
        )
        assert summary.records_returned == 1
        assert summary.records_charged == 1
        assert summary.charge_limit_reached is True

    def test_e2e_ppe_charge_limit_enforced_by_max_paid_dataset_items(
        self, tmp_path: Path, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        run_dir = tmp_path / "run_capped_items"
        result = _run_actor_subprocess(
            run_dir,
            mock_openfda_server,
            {
                "drug_query": "amoxicillin",
                "mode": "both",
                "limit": 10,
            },
            extra_env={"ACTOR_MAX_PAID_DATASET_ITEMS": "1"},
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}"

        dataset_items = _read_dataset_items(run_dir / "storage" / "datasets" / "default")
        charging_items = _read_dataset_items(run_dir / "storage" / "datasets" / "charging-log")
        drug_events = [e for e in charging_items if e.get("event_name") == PPE_EVENT_NAME]
        assert len(dataset_items) == 1
        assert len(drug_events) == 1

    def test_e2e_invalid_input_fails_before_charging(
        self, tmp_path: Path, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        run_dir = tmp_path / "run_invalid"
        result = _run_actor_subprocess(run_dir, mock_openfda_server, {})
        assert result.returncode != 0

        dataset_items = _read_dataset_items(run_dir / "storage" / "datasets" / "default")
        charging_items = _read_dataset_items(run_dir / "storage" / "datasets" / "charging-log")
        assert dataset_items == []
        assert charging_items == []


class TestOrchestratorInProcess:
    async def test_execute_drug_lookup_modes_and_http_404_empty(
        self, monkeypatch: pytest.MonkeyPatch, mock_openfda_server: _FixtureOpenFDAServer
    ) -> None:
        monkeypatch.setenv("FDA_DRUG_LOOKUP_BASE_URL", mock_openfda_server.base_url)

        # shortages_only
        recs_s, diags_s, _ = await execute_drug_lookup(
            ActorInput(drug_query="amoxicillin", mode="shortages_only", shortage_status="Current")
        )
        assert len(recs_s) == 1
        assert recs_s[0].record_type == "SHORTAGE"
        assert [d.source for d in diags_s] == ["FDA_SHORTAGES"]

        # labels_only
        recs_l, diags_l, _ = await execute_drug_lookup(
            ActorInput(drug_query="amoxicillin", mode="labels_only")
        )
        assert len(recs_l) == 1
        assert recs_l[0].record_type == "LABEL"
        assert [d.source for d in diags_l] == ["FDA_LABELS"]

        # HTTP 404 empty on both
        recs_e, diags_e, total_e = await execute_drug_lookup(
            ActorInput(drug_query="nomatchdrug", mode="both")
        )
        assert recs_e == []
        assert total_e == 0
        assert all(d.status == "empty" for d in diags_e)

    async def test_execute_drug_lookup_handles_timeout_gracefully(self) -> None:
        def slow_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated slow openFDA")

        inp = ActorInput(drug_query="amoxicillin", mode="both")
        async with create_http_client(transport=httpx.MockTransport(slow_handler)) as client:
            ranked, diagnostics, total_candidates = await execute_drug_lookup(
                inp, client=client, per_source_timeout=1.0
            )
        assert ranked == []
        assert total_candidates == 0
        assert all(d.status == "degraded" for d in diagnostics)

    async def test_main_in_process_success_for_coverage(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mock_openfda_server: _FixtureOpenFDAServer,
    ) -> None:
        storage_ok = tmp_path / "inproc_ok"
        kv_ok = storage_ok / "key_value_stores" / "default"
        kv_ok.mkdir(parents=True, exist_ok=True)
        (kv_ok / "INPUT.json").write_text(
            json.dumps({"drug_query": "amoxicillin", "mode": "both", "limit": 5}),
            encoding="utf-8",
        )
        monkeypatch.setenv("APIFY_LOCAL_STORAGE_DIR", str(storage_ok))
        monkeypatch.setenv("ACTOR_TEST_PAY_PER_EVENT", "true")
        monkeypatch.setenv("FDA_DRUG_LOOKUP_BASE_URL", mock_openfda_server.base_url)
        monkeypatch.delenv("ACTOR_MAX_PAID_DATASET_ITEMS", raising=False)
        monkeypatch.delenv("ACTOR_MAX_TOTAL_CHARGE_USD", raising=False)

        with pytest.raises(SystemExit) as exc_ok:
            await actor_main()
        assert exc_ok.value.code == 0

        out_ok = _read_kv_json(kv_ok, "OUTPUT")
        assert out_ok["records_returned"] == 2
        assert out_ok["records_charged"] == 2
        assert out_ok["charge_limit_reached"] is False
