import { $, S, apiPost } from "./core.js";

let requestInFlight = false;
let globalHomeRequest = false;
// Set while a HOME ALL started from this page has only been acknowledged.
let homeAcknowledged = false;
let globalHomeError = "";
let stopRequest = false;
let stopError = "";
let stopReceipt = null;

function homingPending(cycle) {
  return ["stopping", "homing"].includes(cycle?.state);
}

function renderGlobalStop(status, latched = S.STATUS?.device_stop_latched) {
  const control = $("global-stop");
  control.hidden = !S.CFG?.device_stop_configured;
  if (control.hidden) return;
  const button = $("b-global-stop");
  const message = $("global-stop-status");
  const report = status?.connection === "live" ? status.report : null;
  const available = status?.stop_available ?? S.STATUS?.device_status?.stop_available;
  const hold = report?.hold;
  const currentHold = hold?.started_ns && (!stopReceipt?.started_ns ||
    hold.started_ns === stopReceipt.started_ns) ? hold : null;
  if (!latched && report?.phase === "ready") { stopReceipt = null; stopError = ""; }
  button.disabled = stopRequest || !available;
  button.title = available ? "Stop InSpatio motion and hold with motors enabled" :
    "Stop and hold unavailable for the current adapter";
  let label = !report ? "OFFLINE" : available ? "" : "LOCKED";
  let detail = "";
  if (available && (latched || stopReceipt) && report) {
    if (currentHold?.state === "feedback_stable") {
      label = "HOLDING";
    } else if (currentHold?.state === "failed" || report.phase === "fault" || report.phase === "disconnected") {
      label = "UNCONFIRMED";
      detail = currentHold?.reason || report.reason;
    } else if (currentHold?.state === "requested" || stopReceipt?.state === "requested") {
      label = "VERIFYING";
    } else if (stopReceipt?.state === "inactive" || (latched && report.phase === "connected")) {
      label = "IDLE";
    }
  }
  if (stopError) {
    label = "UNCONFIRMED";
    detail = stopError;
  }
  message.textContent = stopRequest ? "STOPPING" : label;
  message.title = detail || "";
  button.onclick = async () => {
    if (button.disabled) return;
    stopRequest = true;
    stopReceipt = null;
    stopError = "";
    renderGlobalStop(S.STATUS?.device_status);
    try {
      const response = await apiPost("/api/device_stop", {}, { concurrent: true });
      if (!response.ok) throw new Error(response.error || "Stop not acknowledged");
      stopReceipt = response.hold;
    } catch (error) {
      stopError = error.message;
    } finally {
      stopRequest = false;
      renderGlobalStop(S.STATUS?.device_status);
    }
  };
}

function renderGlobalHome(status) {
  const control = $("global-home");
  control.hidden = !S.CFG?.device_cycle;
  if (control.hidden) return;
  const report = status?.connection === "live" ? status.report : null;
  const cycle = S.STATUS.device_home_cycle;
  const homing = homingPending(cycle) || report?.phase === "homing";
  const button = $("b-global-home");
  const blocked = report ? S.STATUS.device_home_block_reason : "No live device status";
  button.textContent = homing ? "STOP HOME" : "HOME ALL";
  button.disabled = globalHomeRequest || (homing ? !report?.operations?.includes("stop") : !!blocked);
  const message = $("global-home-status");
  const statusLabel = !report ? "OFFLINE" : homing ? (homingPending(cycle) ? cycle.state.toUpperCase() : "HOMING") :
    blocked ? "LOCKED" : cycle?.state?.toUpperCase() || "";
  message.textContent = globalHomeRequest ? "REQUESTING" : globalHomeError ? "ERROR" : statusLabel;
  message.title = globalHomeError || (homing && report ? cycle?.reason : blocked || cycle?.reason) || "";
  button.title = homing && report ? "Stop the current homing job" : blocked || "Move all four arms to home";
  button.onclick = async () => {
    if (button.disabled) return;
    globalHomeRequest = true;
    globalHomeError = "";
    renderGlobalHome(S.STATUS.device_status);
    try {
      const response = await apiPost(homing ? "/api/collect_home_stop" : "/api/collect_home");
      if (!response.ok) throw new Error(response.error || "Homing request failed");
    } catch (error) {
      globalHomeError = error.message;
    } finally {
      globalHomeRequest = false;
      renderGlobalHome(S.STATUS.device_status);
    }
  };
}

function renderOperations(report) {
  const available = new Set(report?.operations || []);
  const phase = report?.phase;
  // The acknowledgement only says the job started; replace it with the outcome.
  if (homeAcknowledged && phase && phase !== "homing" && report?.home?.state &&
      report.home.state !== "homing") {
    homeAcknowledged = false;
    $("device-operation-result").textContent =
      `HOME ALL · ${report.home.state.toUpperCase()} · ${report.home.reason || ""}`;
  }
  const cycle = S.STATUS?.device_home_cycle;
  const homing = homingPending(cycle) || phase === "homing";
  const attached = !!phase && phase !== "disconnected";
  const source = phase === "following" ? (report?.source || "leader") : "";
  const ready = phase === "ready" && !S.STATUS?.device_stop_latched;
  const follow = source === "leader" ? "stop" : ready ? "start" : "prepare";
  function bind(id, operation, text, allowed = true) {
    const button = $(id);
    button.textContent = text;
    button.disabled = requestInFlight || !allowed || !available.has(operation);
    button.title = available.has(operation) ? "" : "Unavailable for the connected ROS2 adapter";
    button.onclick = () => sendOperation(operation, text);
  }
  bind("device-connect", attached ? "disconnect" : "connect", attached ? "DISCONNECT" : "CONNECT",
    !homing && !S.STATUS.device_follow_pending && phase !== "following");
  const idle = attached && !homing && !S.STATUS.device_follow_pending && phase !== "preparing" &&
    report?.hold?.state !== "requested";
  bind("device-follow", follow, { prepare: "PREPARE", start: "FOLLOW", stop: "STOP" }[follow],
    idle && source !== "command");
  // Policy control: the adapter follows joint targets that a DEBUG/EVAL run publishes.
  bind("device-policy", source === "command" ? "stop" : "start_command",
    source === "command" ? "STOP POLICY" : "POLICY CONTROL",
    idle && (source === "command" || ready));
  const canHome = attached && (S.CFG.device_cycle ? !S.STATUS.device_home_block_reason :
    !["following", "preparing"].includes(phase) &&
    !["requested", "failed"].includes(report?.hold?.state) && !S.STATUS.collection_teleop_armed);
  bind("device-home", homing ? "stop" : "home_all", homing ? "STOP HOME" : "HOME ALL", homing || canHome);
  bind("device-check-home", "check_home", "CHECK HOME", attached);
}

async function sendOperation(operation, label) {
  if (requestInFlight) return;
  requestInFlight = true;
  const result = $("device-operation-result");
  result.textContent = `${label} · Waiting for adapter`;
  renderDeviceStatus(S.STATUS?.device_status);
  try {
    const response = await apiPost("/api/device_operation", { operation });
    if (!response.ok) throw new Error(response.error || "Device request failed");
    let detail = response.message;
    try {
      const data = JSON.parse(detail);
      detail = data.home_check ? Object.entries(data.home_check).map(([arm, value]) =>
        `${arm.replaceAll("_", " ")}: ${value}`).join(" · ") : [data.phase, data.reason].filter(Boolean).join(" · ");
    } catch { /* Some adapter acknowledgements are plain text. */ }
    result.textContent = `${label} · ${detail || "Request queued"}`;
    homeAcknowledged = operation === "home_all";
  } catch (error) {
    result.textContent = `${label} · ${error.message}`;
  } finally {
    requestInFlight = false;
    renderDeviceStatus(S.STATUS?.device_status);
  }
}

function renderJointPanel(report) {
  const panel = $("device-qpos");
  const limits = S.CFG.manual_qpos_limits || [];
  if (!panel.childElementCount) {
    for (const side of ["left", "right"]) {
      const label = document.createElement("div");
      label.className = "ms-group";
      label.textContent = `${side}_arm`;
      panel.append(label);
      for (let i = 0; i < 7; i++) {
        const row = document.createElement("label");
        row.className = "ms-row";
        row.dataset.side = side;
        row.dataset.joint = i;
        const index = (side === "right" ? 7 : 0) + i;
        const limit = limits[index];
        const name = i === 6 ? "gripper" : `joint${i + 1}`;
        row.innerHTML = `<span class="ms-j">${name}</span><input type="range" disabled><span class="ms-x"></span>`;
        const range = row.querySelector("input");
        range.min = limit?.min ?? -Math.PI;
        range.max = limit?.max ?? Math.PI;
        range.step = "any";
        panel.append(row);
      }
    }
  }
  const value = (sample, index) => sample?.qpos?.[index];
  const format = (v) => Number.isFinite(v) ? v.toFixed(3) : "—";
  for (const row of panel.querySelectorAll(".ms-row")) {
    const { side, joint } = row.dataset;
    const current = value(report?.states?.[`${side}_follower`], joint);
    const target = value(report?.targets?.[side], joint);
    const range = row.querySelector("input");
    range.value = target ?? current ?? range.min;
    row.querySelector(".ms-x").textContent = `${format(target)} / ${format(current)}`;
  }
}

function renderDeviceStatus(status) {
  renderGlobalHome(status);
  if (S.ACTIVE_TAB !== "device") return;
  const report = status?.connection === "live" ? status.report : null;
  const devices = Object.values(report?.devices || {});
  // Connected: some role reports fresh feedback and none has gone stale.
  const connected = devices.some((d) => d.feedback === "fresh") &&
    !devices.some((d) => d.feedback === "stale");
  const banner = $("device-banner");
  banner.classList.toggle("device-connected", connected);
  $("device-link").textContent = connected ? (report.backend === "sim" ? "SIMULATOR CONNECTED" : "ROBOT CONNECTED")
    : report ? "AWAITING FOLLOWER FEEDBACK"
    : status?.connection === "stale" ? "Telemetry expired" : "Waiting for telemetry";
  const following = report?.phase === "following";
  $("device-teleop-status").textContent = following
    ? `${report.source === "command" ? "POLICY" : "LEADER"} · FOLLOWING` : "NOT FOLLOWING";
  $("device-lock").textContent = report?.backend === "sim" ? "SIMULATOR CONTROLS" :
    report?.operations?.length ? "ADAPTER CONTROLS" : "MOTION LOCKED";
  $("device-lock").title = S.CFG.real_commands_disabled_reason || "Motion is managed by the device adapter.";
  const labels = S.CFG.device_labels || {};
  for (const [id, key] of [["device-robot", "robot"], ["device-teleop", "teleop"], ["device-camera", "cameras"]]) {
    $(id).options[0].textContent = labels[key] || "—";
  }
  for (const id of ["bm-send", "bm-home", "manual-tune-publish-rate", "b-manual-tune-apply"]) {
    $(id).disabled = true;
    $(id).title = $("device-lock").title;
  }
  const cycle = S.STATUS?.device_home_cycle;
  $("device-phase").textContent = [report?.backend, report?.phase,
    cycle?.state === "failed" || homingPending(cycle) ? cycle.reason : report?.reason]
    .filter(Boolean).join(" · ");
  const lastFault = report?.last_follow_fault;
  const followFault = $("device-follow-fault");
  followFault.hidden = !lastFault?.reason;
  followFault.textContent = lastFault?.reason ? [
    "Last follow fault",
    new Date(lastFault.wall_ns / 1e6).toLocaleString(),
    lastFault.reason,
    lastFault.hold_error,
  ].filter(Boolean).join(" · ") : "";
  $("device-rows").replaceChildren(...Object.entries(report?.devices || {}).flatMap(([id, device]) => {
    const heading = document.createElement("dt");
    heading.textContent = id.replaceAll("_", " ");
    const body = document.createElement("dd");
    const age = device.feedback_age_s;
    const axes = device.motors_enabled || [];
    const enabled = axes.filter((axis) => axis === true).length;
    const mode = [device.mode, device.teach_status].filter(Boolean).join(" / ");
    body.textContent = [
      device.port ?? "Unknown interface", mode || "Unknown mode",
      device.feedback === "fresh" ? "Recent" : "No recent frames",
      Number.isFinite(age) ? `${age.toFixed(2)} s` : null,
      axes.length && axes.every((axis) => typeof axis === "boolean") ? `axes ${enabled}/${axes.length}` : null,
      device.fault_code == null ? null : `fault 0x${device.fault_code.toString(16)}`,
    ].filter(Boolean).join(" · ");
    return [heading, body];
  }));
  renderJointPanel(report);
  renderOperations(report);
}

export { renderDeviceStatus, renderGlobalStop };
