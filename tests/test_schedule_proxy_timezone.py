"""Regression tests for Issue #309: proxy/environment timezone-aware scheduled tasks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import db, scheduler, security
from moltskin.services.core.main import app
from moltskin.services.routers.common import ScheduleCreate, ScheduleUpdate
from moltskin.services.routers.schedules import create_schedule_record, list_schedule_records, update_schedule_record

REPO_ROOT = Path(__file__).resolve().parents[1]
NODE_BIN = shutil.which("node")


def _seed_profile_with_proxy(
    pid: str,
    name: str,
    *,
    proxy_id: str | None = None,
    proxy_tz: str | None = None,
    proxy_country: str | None = None,
    browser_tz: str = "",
) -> None:
    now = db.now()
    with db.session() as conn:
        if proxy_id:
            conn.execute(
                "INSERT INTO proxies(id, name, protocol, host, port, country, timezone, status, created_at, updated_at) "
                "VALUES (?, ?, 'http', '198.51.100.1', 8080, ?, ?, 'ok', ?, ?)",
                (proxy_id, f"px-{pid}", proxy_country, proxy_tz, now, now),
            )
        conn.execute(
            "INSERT INTO profiles(id, name, proxy_id, os, engine, browser_timezone, user_data_dir, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'native', 'chromium', ?, ?, 'ready', ?, ?)",
            (pid, name, proxy_id, browser_tz, f"/tmp/{pid}", now, now),
        )


def test_profile_timezone_resolution_priority(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "moltskin.db")
    db.init_db()
    _seed_profile_with_proxy("pf_uk", "UK Win", proxy_id="px_uk", proxy_tz="Europe/London", proxy_country="GB", browser_tz="Asia/Shanghai")
    _seed_profile_with_proxy("pf_jp", "JP Win", proxy_id="px_jp", proxy_tz=None, proxy_country="JP", browser_tz="America/New_York")
    _seed_profile_with_proxy("pf_br", "BrowserTZ Win", browser_tz="America/Los_Angeles")
    _seed_profile_with_proxy("pf_none", "NoTZ Win")

    profs = {p["id"]: p for p in scheduler.resolve_profiles({"target_type": "all", "target_ids": []})}
    assert scheduler.profile_timezone_name(profs["pf_uk"]) == "Europe/London"
    assert scheduler.profile_timezone_name(profs["pf_jp"]) == "Asia/Tokyo"
    assert scheduler.profile_timezone_name(profs["pf_br"]) == "America/Los_Angeles"
    assert scheduler.profile_timezone_name(profs["pf_none"]) == ""


def test_proxy_timezone_mode_triggers_each_window_at_its_own_local_time(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "moltskin.db")
    db.init_db()
    _seed_profile_with_proxy("pf_uk", "London Win", proxy_id="px_uk", proxy_tz="Europe/London", proxy_country="GB")
    _seed_profile_with_proxy("pf_la", "LA Win", proxy_id="px_la", proxy_tz="America/Los_Angeles", proxy_country="US")

    ran_profiles: list[str] = []

    def _fake_action(schedule, profile, cfg, perms, lease):
        ran_profiles.append(profile["id"])
        return "ok"

    prev_handler = scheduler._PLUGIN_ACTIONS.get("social_warmup")
    scheduler.register_action("social_warmup", _fake_action)
    try:
        tok = security.get_token()
        with TestClient(app, headers={"Authorization": f"Bearer {tok}"}) as client:
            r = client.post(
                "/api/v1/schedules",
                json={
                    "name": "Morning Warmup by Proxy TZ",
                    "action": "social_warmup",
                    "mode": "daily",
                    "time_of_day": "09:00",
                    "weekdays": [1, 2, 3, 4, 5, 6, 7],
                    "target_type": "ids",
                    "target_ids": ["pf_uk", "pf_la"],
                    "task_config": {
                        "timezone_mode": "proxy",
                        "jitter_minutes": 0,
                        "stagger_seconds": 0,
                    },
                },
            )
            assert r.status_code == 201, r.text
            sched_id = r.json()["data"]["id"]

        def _load():
            with db.session() as conn:
                return scheduler.load_schedule(conn.execute("SELECT * FROM schedules WHERE id=?", (sched_id,)).fetchone())

        # 1) 2026-07-01 08:02 UTC == 09:02 Europe/London (BST, UTC+1!) == 01:02 America/Los_Angeles (PDT, UTC-7)
        # Only London window is due!
        t_london = datetime(2026, 7, 1, 8, 2, tzinfo=timezone.utc)
        assert scheduler._due(_load(), now=t_london) is True
        res1 = scheduler.run_schedule(_load(), scheduled_only=True, now=t_london)
        assert res1["ok"] == 1
        assert ran_profiles == ["pf_uk"]

        # 2) Same minute tick again -> London already ran, LA not due yet -> _due is False!
        assert scheduler._due(_load(), now=datetime(2026, 7, 1, 8, 4, tzinfo=timezone.utc)) is False

        # 3) 2026-07-01 16:02 UTC == 17:02 Europe/London == 09:02 America/Los_Angeles (PDT, UTC-7!)
        # Now LA window is due and runs cleanly even though London already ran earlier today!
        t_la = datetime(2026, 7, 1, 16, 2, tzinfo=timezone.utc)
        assert scheduler._due(_load(), now=t_la) is True
        res2 = scheduler.run_schedule(_load(), scheduled_only=True, now=t_la)
        assert res2["ok"] == 1
        assert ran_profiles == ["pf_uk", "pf_la"]

        # 4) Same minute again -> both ran today -> False!
        assert scheduler._due(_load(), now=datetime(2026, 7, 1, 16, 4, tzinfo=timezone.utc)) is False
    finally:
        if prev_handler is not None:
            scheduler.register_action("social_warmup", prev_handler)
        else:
            scheduler.unregister_action("social_warmup")


def test_custom_timezone_mode_and_next_run_and_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "moltskin.db")
    db.init_db()
    tok = security.get_token()
    with TestClient(app, headers={"Authorization": f"Bearer {tok}"}) as client:
        # Invalid timezone rejected with 422
        r_bad = client.post(
            "/api/v1/schedules",
            json={
                "name": "Bad TZ",
                "action": "launch",
                "mode": "daily",
                "time_of_day": "09:00",
                "target_type": "all",
                "target_ids": [],
                "task_config": {"timezone_mode": "custom", "timezone": "Not/A_Real_Zone"},
            },
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "INVALID_TIMEZONE"

        # Valid custom timezone America/New_York
        r_ok = client.post(
            "/api/v1/schedules",
            json={
                "name": "NY Morning",
                "action": "launch",
                "mode": "daily",
                "time_of_day": "09:00",
                "target_type": "all",
                "target_ids": [],
                "task_config": {"timezone_mode": "custom", "timezone": "America/New_York"},
            },
        )
        assert r_ok.status_code == 201, r_ok.text
        sched = r_ok.json()["data"]
        assert sched["task_config"]["timezone_mode"] == "custom"
        assert sched["task_config"]["timezone"] == "America/New_York"

    # In winter (EST = UTC-5), 2026-12-30 14:03 UTC == 09:03 America/New_York -> due!
    t_ny_winter = datetime(2026, 12, 30, 14, 3, tzinfo=timezone.utc)
    assert scheduler._due(sched, now=t_ny_winter) is True

    # Before 09:00 NY (13:00 UTC == 08:00 EST), next_run returns 09:00-05:00
    nxt = scheduler.next_run(sched, now=datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc))
    assert nxt is not None
    nxt_dt = datetime.fromisoformat(nxt)
    assert nxt_dt == datetime(2026, 12, 30, 9, 0, tzinfo=ZoneInfo("America/New_York"))


def test_proxy_timezone_once_schedule_waits_for_all_timezones_before_disabling(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "moltskin.db")
    db.init_db()
    _seed_profile_with_proxy("pf_jp", "Tokyo Win", proxy_id="px_jp", proxy_tz="Asia/Tokyo")
    _seed_profile_with_proxy("pf_uk", "London Win", proxy_id="px_uk", proxy_tz="Europe/London")

    ran: list[str] = []
    prev_handler = scheduler._PLUGIN_ACTIONS.get("social_warmup")
    scheduler.register_action("social_warmup", lambda s, p, c, pe, l: (ran.append(p["id"]) or "ok"))
    try:
        tok = security.get_token()
        with TestClient(app, headers={"Authorization": f"Bearer {tok}"}) as client:
            r = client.post(
                "/api/v1/schedules",
                json={
                    "name": "One-shot local 10:00",
                    "action": "social_warmup",
                    "mode": "once",
                    "time_of_day": "10:00",
                    "target_type": "ids",
                    "target_ids": ["pf_jp", "pf_uk"],
                    "task_config": {
                        "run_at": "2099-12-30T10:00",
                        "timezone_mode": "proxy",
                        "stagger_seconds": 0,
                    },
                },
            )
            assert r.status_code == 201
            sid = r.json()["data"]["id"]

        def _load():
            with db.session() as conn:
                return scheduler.load_schedule(conn.execute("SELECT * FROM schedules WHERE id=?", (sid,)).fetchone())

        # 2099-12-30 01:05 UTC == 10:05 Asia/Tokyo -> Tokyo runs, schedule MUST stay enabled for London!
        scheduler.run_schedule(_load(), scheduled_only=True, now=datetime(2099, 12, 30, 1, 5, tzinfo=timezone.utc))
        assert ran == ["pf_jp"]
        assert _load()["enabled"] == 1

        # 2099-12-30 10:05 UTC == 10:05 Europe/London -> London runs, NOW all targets done -> auto-disabled!
        scheduler.run_schedule(_load(), scheduled_only=True, now=datetime(2099, 12, 30, 10, 5, tzinfo=timezone.utc))
        assert ran == ["pf_jp", "pf_uk"]
        assert _load()["enabled"] == 0
    finally:
        if prev_handler is not None:
            scheduler.register_action("social_warmup", prev_handler)
        else:
            scheduler.unregister_action("social_warmup")


def _run_schedule_modal_edit_in_node(schedule_obj: dict, mutate_js: str) -> dict:
    """Load real `web/js/cookies-schedules.js` in Node, open the edit modal, apply DOM edits, and capture PATCH."""
    script = r"""
const fs = require("fs");
const vm = require("vm");

const src = fs.readFileSync("web/js/cookies-schedules.js", "utf8");
const scheduleInput = JSON.parse(process.argv[1]);
const mutateCode = process.argv[2];

const elements = new Map();
function makeEl(id) {
  return {
    id,
    value: "",
    checked: false,
    disabled: false,
    hidden: false,
    textContent: "",
    innerHTML: "",
    style: { display: "" },
    dataset: {},
    options: [],
    appendChild(opt) { this.options.push(opt); },
    replaceChildren() { this.innerHTML = ""; },
    addEventListener() {},
    querySelectorAll(sel) {
      if (id === "scWeekdays") return this._weekdayInputs || [];
      return [];
    },
  };
}
function getEl(id) {
  if (!elements.has(id)) {
    const el = makeEl(id);
    if (id === "scWeekdays") {
      el._weekdayInputs = [1, 2, 3, 4, 5, 6, 7].map((n) => ({ value: String(n), checked: true }));
    }
    if (id === "scCustomTz") {
      el.options = [{ value: "America/Los_Angeles" }, { value: "Asia/Tokyo" }, { value: "UTC" }];
    }
    elements.set(id, el);
  }
  return elements.get(id);
}

const apiCalls = [];
const ctx = {
  console,
  Date,
  Intl,
  JSON,
  Math,
  Number,
  Boolean,
  String,
  Array,
  Set,
  Map,
  Promise,
  window: { MOLTSKIN_EXTENSIONS: [] },
  state: { schedules: [scheduleInput], groups: [], profiles: [] },
  $: (id) => getEl(id),
  esc: (s) => String(s ?? ""),
  icon: () => "",
  fmtTime: (s) => String(s ?? ""),
  profileSeq: () => 1,
  setNavBadge: () => {},
  openModal: () => {},
  closeModal: () => {},
  toast: (msg, isErr) => { if (isErr) throw new Error("toast error: " + msg); },
  askConfirm: async () => true,
  refresh: async () => {},
  api: async (path, opts) => {
    apiCalls.push({ path, method: (opts && opts.method) || "GET", body: opts && opts.body ? JSON.parse(opts.body) : null });
    return path === "/schedules" ? [] : { items: [] };
  },
  document: {
    createElement: () => ({ value: "", textContent: "", hidden: false, disabled: false }),
    querySelector: () => ({ hidden: false, disabled: false }),
    querySelectorAll: () => [],
  },
};

vm.runInNewContext(src, ctx);
(async () => {
  await ctx.openScheduleModal(scheduleInput);
  const displayedOnceAt = getEl("scOnceAt").value;
  vm.runInNewContext(mutateCode, { $: ctx.$ });
  await getEl("saveSchedule").onclick();
  const patch = apiCalls.find((c) => c.method === "PATCH");
  console.log(JSON.stringify({ displayedOnceAt, patch }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [NODE_BIN, "-e", script, json.dumps(schedule_obj, ensure_ascii=False), mutate_js],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not NODE_BIN, reason="node not installed")
def test_schedule_modal_rename_preserves_offset_and_seconds_instant(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "moltskin.db")
    db.init_db()
    tok = security.get_token()
    with TestClient(app, headers={"Authorization": f"Bearer {tok}"}) as client:
        # 1. Offset-aware `run_at` with seconds: 10:00:45 UTC == 19:00:45 Asia/Tokyo (+09:00)
        created = (
            client.post(
                "/api/v1/schedules",
                json={
                    "name": "tokyo-close",
                    "action": "ai_agent",
                    "mode": "once",
                    "time_of_day": "09:00",
                    "target_type": "all",
                    "target_ids": [],
                    "task_config": {
                        "agent_prompt": "Check inbox",
                        "timezone_mode": "custom",
                        "timezone": "Asia/Tokyo",
                        "run_at": "2099-01-05T10:00:45+00:00",
                    },
                },
            )
            .raise_for_status()
            .json()["data"]
        )
        sid = created["id"]
        assert created["next_run_at"] == "2099-01-05T19:00:45+09:00"

        def _load_row():
            with db.session() as conn:
                return scheduler.load_schedule(conn.execute("SELECT * FROM schedules WHERE id=?", (sid,)).fetchone())

        assert scheduler._due(_load_row(), now=datetime(2099, 1, 5, 1, 0, tzinfo=timezone.utc)) is False

        # Only rename in the modal -> displays 19:00 Tokyo time, omits `run_at` on PATCH, preserves exact instant
        out_rename = _run_schedule_modal_edit_in_node(created, '$("scName").value = "renamed";')
        assert out_rename["displayedOnceAt"] == "2099-01-05T19:00"
        assert not {"run_at", "timezone_mode", "timezone"}.intersection(out_rename["patch"]["body"]["task_config"])

        after_rename = (
            client.patch(f"/api/v1/schedules/{sid}", json=out_rename["patch"]["body"])
            .raise_for_status()
            .json()["data"]
        )
        assert after_rename["name"] == "renamed"
        assert after_rename["task_config"]["run_at"] == "2099-01-05T10:00:45+00:00"
        assert after_rename["next_run_at"] == "2099-01-05T19:00:45+09:00"
        assert scheduler._due(_load_row(), now=datetime(2099, 1, 5, 1, 0, tzinfo=timezone.utc)) is False
        assert scheduler._due(_load_row(), now=datetime(2099, 1, 5, 10, 1, tzinfo=timezone.utc)) is True

        # Only toggle permission (`publish = true`) -> still preserves exact offset and seconds
        out_perm = _run_schedule_modal_edit_in_node(after_rename, '$("scPermPublish").checked = true;')
        assert not {"run_at", "timezone_mode", "timezone"}.intersection(out_perm["patch"]["body"]["task_config"])
        after_perm = (
            client.patch(f"/api/v1/schedules/{sid}", json=out_perm["patch"]["body"])
            .raise_for_status()
            .json()["data"]
        )
        assert after_perm["permissions"]["publish"] is True
        assert after_perm["task_config"]["run_at"] == "2099-01-05T10:00:45+00:00"
        assert after_perm["next_run_at"] == "2099-01-05T19:00:45+09:00"

        # Explicitly edit `#scOnceAt` -> sends new `run_at` in Asia/Tokyo and updates `next_run_at`
        out_retime = _run_schedule_modal_edit_in_node(after_perm, '$("scOnceAt").value = "2099-01-05T21:15";')
        assert out_retime["patch"]["body"]["task_config"]["run_at"] == "2099-01-05T21:15"
        after_retime = (
            client.patch(f"/api/v1/schedules/{sid}", json=out_retime["patch"]["body"])
            .raise_for_status()
            .json()["data"]
        )
        assert after_retime["next_run_at"] == "2099-01-05T21:15:00+09:00"

        # Explicitly changing the zone must still submit the displayed wall time.
        zone_edit = _run_schedule_modal_edit_in_node(after_retime, '$("scCustomTz").value = "UTC";')
        zone_patch = zone_edit["patch"]["body"]
        assert zone_patch["task_config"]["run_at"] == "2099-01-05T21:15"
        changed = client.patch(f"/api/v1/schedules/{sid}", json=zone_patch).raise_for_status().json()["data"]
        assert changed["next_run_at"] == "2099-01-05T21:15:00+00:00"

        # 2. Naive `run_at` input (no offset) preserves wall-clock time on rename and updates when edited
        naive_sched = (
            client.post(
                "/api/v1/schedules",
                json={
                    "name": "naive-tokyo",
                    "action": "stop",
                    "mode": "once",
                    "time_of_day": "09:00",
                    "target_type": "all",
                    "target_ids": [],
                    "task_config": {
                        "timezone_mode": "custom",
                        "timezone": "Asia/Tokyo",
                        "run_at": "2099-01-06T14:30",
                    },
                },
            )
            .raise_for_status()
            .json()["data"]
        )
        out_naive = _run_schedule_modal_edit_in_node(naive_sched, '$("scName").value = "naive-renamed";')
        assert out_naive["displayedOnceAt"] == "2099-01-06T14:30"
        after_naive = (
            client.patch(f"/api/v1/schedules/{naive_sched['id']}", json=out_naive["patch"]["body"])
            .raise_for_status()
            .json()["data"]
        )
        assert after_naive["name"] == "naive-renamed"
        assert after_naive["task_config"]["run_at"] == "2099-01-06T14:30"
        assert after_naive["next_run_at"] == "2099-01-06T14:30:00+09:00"


@pytest.mark.skipif(not NODE_BIN, reason="node not installed")
@pytest.mark.parametrize("offset", ["Z", "+00", "-04", "+0530", "+00:00:00", "+05:30:50", "-013030", "+02:00:45.5"])
def test_schedule_modal_displays_backend_iso_offsets(offset):
    run_at = "2099-01-05T10:00:45" + offset
    schedule = {
        "id": "once-offset",
        "name": "original",
        "action": "stop",
        "mode": "once",
        "task_config": {"timezone_mode": "custom", "timezone": "Asia/Tokyo", "run_at": run_at},
    }
    expected = scheduler.parse_run_at(run_at).astimezone(ZoneInfo("Asia/Tokyo"))
    edit = _run_schedule_modal_edit_in_node(schedule, '$("scName").value = "renamed";')
    assert edit["displayedOnceAt"] == expected.strftime("%Y-%m-%dT%H:%M")
    assert "run_at" not in edit["patch"]["body"]["task_config"]


@pytest.mark.skipif(not NODE_BIN, reason="node not installed")
def test_schedule_modal_rename_preserves_partial_proxy_runs(data_dir, monkeypatch):
    db.init_db()
    _seed_profile_with_proxy("uk", "London", browser_tz="Europe/London")
    _seed_profile_with_proxy("la", "LA", browser_tz="America/Los_Angeles")
    ran = []

    def record_run(schedule, profile, cfg, perms, lease):
        ran.append(profile["id"])
        return "ok"

    monkeypatch.setitem(scheduler._PLUGIN_ACTIONS, "social_warmup", record_run)
    created = create_schedule_record(
        ScheduleCreate(
            name="original",
            action="social_warmup",
            mode="once",
            time_of_day="09:00",
            target_type="all",
            task_config={"run_at": "2099-01-05T10:00", "timezone_mode": "custom", "timezone": "Asia/Tokyo"},
        )
    )
    sid = created["id"]
    # A partial API update keeps the previous custom zone hidden in proxy mode.
    switched = update_schedule_record(sid, ScheduleUpdate(task_config={"timezone_mode": "proxy"}))
    assert switched["task_config"]["timezone"] == "Asia/Tokyo"
    london = datetime(2099, 1, 5, 10, 1, tzinfo=timezone.utc)
    scheduler.run_schedule(switched, scheduled_only=True, now=london)
    assert ran == ["uk"]

    (before,) = list_schedule_records()
    edit = _run_schedule_modal_edit_in_node(before, '$("scName").value = "renamed";')
    after = update_schedule_record(sid, ScheduleUpdate(**edit["patch"]["body"]))
    assert after["name"] == "renamed"
    assert not scheduler._due(after, now=london)
    assert after["last_run_at"] == before["last_run_at"]
    assert after["next_run_at"] == before["next_run_at"]
    assert not {"run_at", "timezone_mode", "timezone"}.intersection(edit["patch"]["body"]["task_config"])
    scheduler.run_schedule(after, scheduled_only=True, now=london.replace(hour=18))
    assert ran == ["uk", "la"]
