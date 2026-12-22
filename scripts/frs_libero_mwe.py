#!/usr/bin/env python3
"""Minimal working example of Flow Reversal Steering (FRS).

Base policy and settings follow the FRS paper
(flow-reversal-steering.github.io, Sec. 5.1, App. B.2, App. C.5, App. E.1,
Table 1): pi0.5-LIBERO -- a flow-matching VLA that was NOT trained on
LIBERO-90, so it has broad but coarse priors on 90's tasks.

Default task: LIBERO-90 task 3 ("KITCHEN_SCENE10 put the butter at the back in
the top drawer of the cabinet and close it"), one of the 10 hard tasks
(App. E.3.2). Task 13 ("KITCHEN_SCENE2 put the black bowl at the front on the
plate") is the illustrative FRS example in App. B.2 / Fig. 12(a) and a member
of the 15-task DSBC subset (App. E.2.1); select it with --task-id 13.

At each replan step we:
  1. Query the human reasoner for a coarse cardinal direction (W/A/S/D/Q/E),
     following FRS App. D.1 (translation only; rotations are never commanded
     from the keyboard).
  2. Tile the direction across the whole chunk (action_horizon, 7). Per FRS
     App. C.5 (points 1-2), averaging & repeating the reference along the
     chunk axis still finds good noises, so we use a single repeated
     directional delta-EE command as the reference action.
  3. Run flow reversal to obtain the noise a_hat_0 = mu_theta^{-1}(a_ref, o)
     using the base pi0.5 velocity field with 10 Euler steps (App. C.5).
  4. Re-denoise with pi0.5 to get a_hat_1 = mu_theta(a_hat_0, o) -- an
     in-distribution action biased toward the human's coarse direction.
  5. Execute the first 10 of a_hat_1 (chunk execution horizon = 10 per
     App. E.1), then replan.

Two input backends:
  --backend web (default): start a small HTTP server (headless, EGL rendering)
                           that serves a browser control panel showing the
                           live agentview frame and accepting WASDQE/G/N
                           keypresses. The panel has no authentication, so it
                           binds to 127.0.0.1 (--host) by default. On a remote
                           GPU machine, forward the port over SSH instead of
                           binding a public interface:
                               ssh -L 8000:127.0.0.1:8000 <remote-host>
                           then open http://localhost:8000 in your local browser.
  --backend stdin:         read directions from the terminal.

Recording warm-start demos (--record-demo): every successful episode is saved
under --demo-dir as ``task{ID}_ep{K}_raw.npz`` (observations, executed 7-D
action chunks and coarse action indices; used by AnchorQ / FRS Candidate-Q,
which rebuilds its candidate bank via flow reversal) and
``task{ID}_ep{K}_noise.npz`` (the flow-reversed noise per decision; used by
DSRL), plus an ``.mp4`` of the episode. Pass the stem
``<demo-dir>/task{ID}_ep{K}`` as ``training.warmstart_demo_path``.

Only the zero-shot FRS variant is implemented here; no training is performed.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import pathlib
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# JAX config must come before any jax imports.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "LIBERO"))
# Vendored openpi (normally installed in editable mode by `uv sync`; the paths
# below also make the script work when run with PYTHONPATH only).
sys.path.insert(0, str(REPO_ROOT / "third_party" / "openpi" / "src"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "openpi" / "packages" / "openpi-client" / "src"))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools

from anchorq.utils.pi0_integration import Pi0Wrapper

# Hard-10 task (App. E.3.2). The FRS App. B.2 / Fig. 12(a) illustrative task is 13
# (KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate).
FRS_DEFAULT_TASK_ID = 3  # KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it
LIBERO_ENV_RESOLUTION = 256
DUMMY_ACTION = [0.0] * 6 + [-1.0]

# Direction table. FRS App. D.1 defines the six keys W/A/S/D/Q/E as the three
# translational Cartesian axes (forward/back, left/right, up/down) with rotations
# never commanded from the keyboard. App. D.1 itself doesn't fix the frame; here
# we ground it in LIBERO's actual controller.
#
# LIBERO uses robosuite OSC_POSE with control_delta=True (see robosuite's
# osc_pose.json + osc.py: set_goal_position adds the delta to sim.data.site_xpos
# of the eef), so the delta-EE action (dx, dy, dz, dR, dP, dY, gripper) is
# expressed in the **MuJoCo world frame**. For LIBERO's Panda, the base sits at
# (-0.16 - table_length/2, 0, 0) facing +x, so:
#   +x world = robot forward   (W)
#   +y world = robot's left    (A)          -y world = robot's right (D)
#   +z world = up              (Q)          -z world = down          (E)
# This matches the (forward, right, up) axis labels in the Fig. 12 caption.
# App. D.2 confirms that for LIBERO the first three action dims are Cartesian.
DIRECTIONS = {
    "w": np.array([+1.0, 0.0, 0.0], dtype=np.float32),
    "s": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "a": np.array([0.0, +1.0, 0.0], dtype=np.float32),
    "d": np.array([0.0, -1.0, 0.0], dtype=np.float32),
    "q": np.array([0.0, 0.0, +1.0], dtype=np.float32),
    "e": np.array([0.0, 0.0, -1.0], dtype=np.float32),
}
# Note: FRS App. D.1 defines *three* gripper states (open / closed / **noise** --
# in "noise" the gripper action is held and its noise element is randomized so
# the policy can freely open/close). This MWE's 'g' key only toggles open<->closed.


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    import math
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _get_libero_env(task, resolution: int, seed: int):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env


def _pi0_obs(raw_obs: dict, prompt: str, resize: int) -> dict:
    img = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize, resize))
    state = np.concatenate([
        raw_obs["robot0_eef_pos"],
        _quat2axisangle(raw_obs["robot0_eef_quat"]),
        raw_obs["robot0_gripper_qpos"],
    ])
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": state.astype(np.float32),
        "prompt": prompt,
    }


def _parse_key_sequence(raw: str) -> tuple[np.ndarray | None, int, bool, bool, int | None]:
    """Parse a WASDQE/G/N/R/T key sequence.

    Returns (direction, gripper_toggle, defer, reset, switch_task_id).

    - direction is a unit 3-vector in (dx, dy, dz) delta-EE space, or None.
    - gripper_toggle: number of 'g' presses in this submission, mod 2. The main
      loop uses this to XOR-flip a persistent latched gripper state, so a single
      'g' press always inverts the current state (open<->close).
    - defer = True if 'n' was pressed (skip steering, sample straight from base policy).
    - reset = True if 'r' was pressed (reset the environment to its init state).
    - switch_task_id: int id if the operator typed ``t<N>`` (e.g. ``t28``); None otherwise.
      Task switch takes precedence over every other key in the same submission --
      the env is closed and reopened for the new task, and the current frame
      buffer / demo-in-progress are discarded.
    """
    raw = raw.strip().lower()
    # Task-switch has to be parsed as a token: "t28" -> task 28. Ignore leading/
    # trailing whitespace already stripped; scan for a 't' followed by digits.
    import re
    m = re.search(r"t(\d+)", raw)
    if m:
        return None, 0, False, False, int(m.group(1))
    g_count = 0
    direction = None
    for ch in raw:
        if ch == "r":
            return None, 0, False, True, None
        if ch in DIRECTIONS:
            direction = DIRECTIONS[ch] if direction is None else direction + DIRECTIONS[ch]
        elif ch == "g":
            g_count += 1
        elif ch == "n":
            return None, 0, True, False, None
    if direction is not None:
        n = np.linalg.norm(direction)
        if n > 0:
            direction = direction / n
    return direction, (g_count % 2), False, False, None


def _direction_to_discrete_idx(direction: np.ndarray | None) -> int:
    """Map a unit 3-vector to DiscreteCardinalActionWrapper's idx (0=defer, 1..6=cardinals).

    Matches the (axis, sign) table in
    ``anchorq/envs/discrete_action_wrapper.py::_CARDINAL_TO_AXIS``.
    Non-cardinal or None directions collapse to idx 0 (defer to pi0).
    """
    if direction is None:
        return 0
    axis = int(np.argmax(np.abs(direction)))
    sign = int(np.sign(direction[axis]))
    if sign == 0:
        return 0
    # (axis, sign) -> idx per _CARDINAL_TO_AXIS: (0,+)=1 (0,-)=2 (1,+)=3 (1,-)=4 (2,+)=5 (2,-)=6
    table = {(0, +1): 1, (0, -1): 2, (1, +1): 3, (1, -1): 4, (2, +1): 5, (2, -1): 6}
    return table.get((axis, sign), 0)


def _make_raw_teleop_chunk(
    direction: np.ndarray,
    gripper_state: float,
    replan_steps: int,
    step_scale: float,
) -> np.ndarray:
    """Build a raw 7-D delta-EE chunk (no pi0) that tiles the cardinal direction.

    Rotations are always 0 (matches FRS App. D.1 keyboard scheme). Gripper is
    latched at the operator-selected state (open=-1, closed=+1).
    """
    a = np.zeros(7, dtype=np.float32)
    a[:3] = direction * float(step_scale)
    a[6] = float(gripper_state)
    return np.broadcast_to(a[None, :], (int(replan_steps), 7)).astype(np.float32).copy()


def _extract_libero_action_quantiles(policy) -> tuple[np.ndarray, np.ndarray]:
    """Pull the LIBERO action q01/q99 out of the loaded openpi policy's input transform chain.

    openpi's `policy_config.create_trained_policy` composes a `Normalize` transform with the
    checkpoint's norm stats. We fish it out (rather than re-loading the JSON) so this stays
    correct if a different checkpoint's stats get injected.
    """
    from openpi.transforms import CompositeTransform, Normalize
    transform = policy._input_transform
    normalize = None
    if isinstance(transform, CompositeTransform):
        for t in transform.transforms:
            if isinstance(t, Normalize) and t.norm_stats is not None:
                normalize = t
                break
    if normalize is None:
        raise RuntimeError("Could not locate the Normalize transform on the pi0 policy.")
    if not normalize.use_quantiles:
        raise RuntimeError(
            "pi0.5-LIBERO is expected to use quantile normalization; got z-score. "
            "The reference-action construction here assumes quantile norm (App. D.2)."
        )
    stats = normalize.norm_stats["actions"]
    q01 = np.asarray(stats.q01, dtype=np.float32)
    q99 = np.asarray(stats.q99, dtype=np.float32)
    return q01, q99


def _make_reference_chunk(
    direction: np.ndarray,
    gripper_cmd: int,
    action_horizon: int,
    step_scale: float,
    action_q01: np.ndarray,
    action_q99: np.ndarray,
    raw_action_dim: int = 7,
) -> np.ndarray:
    """Build the coarse reference action chunk fed to flow reversal.

    FRS App. D.2 (LIBERO VLM interface) specifies that reference actions are
    **normalized Cartesian actions**: +1 along an axis means moving the maximum
    delta value recorded in the normalization statistics, -1 the minimum, and 0
    the halfway point. pi0.5-LIBERO's inference pipeline applies quantile
    normalization (Normalize with use_quantiles=True) inside `reverse_flow`
    before the chunk hits the model, mapping raw x -> 2*(x-q01)/(q99-q01) - 1.
    So to end up at normalized magnitude `step_scale` (typical 0.5-1.0), we
    must build the raw chunk by inverting that map. Rotations get normalized-0
    (paper: "unnormalized rotations are set to 0" i.e. the mean of q01/q99),
    and the gripper likewise sits at normalized 0 when the operator hasn't
    pressed 'g' (again per App. D.2: "halfway between fully open and closed").

    Per FRS App. C.5 takeaways 1-2 the reference action can still be averaged
    and repeated along the chunk axis and recover a good noise, so we tile the
    same command across `action_horizon`.
    """
    q01 = action_q01.astype(np.float32)
    q99 = action_q99.astype(np.float32)
    span = (q99 - q01) + 1e-6

    def denorm(v_norm: float, i: int) -> float:
        # inverse of Normalize._normalize_quantile on axis i:
        # raw = (v_norm + 1) / 2 * (q99 - q01) + q01
        return float((v_norm + 1.0) * 0.5 * span[i] + q01[i])

    ref_raw = np.zeros(raw_action_dim, dtype=np.float32)
    # Translations: reference lives in normalized space, so denorm ±step_scale
    # so Normalize inside reverse_flow puts it back at ±step_scale.
    for i in range(3):
        ref_raw[i] = denorm(float(direction[i]) * float(step_scale), i)
    # Rotations (indices 3..5): "All unnormalized rotations are set to 0 (none)"
    # -- App. D.2 sets these at *raw* 0 (which may or may not be normalized 0).
    ref_raw[3:6] = 0.0
    # Gripper (index 6): halfway between open/closed = normalized 0, i.e. denorm(0).
    # If the operator commanded a gripper, use ±1 normalized.
    if gripper_cmd != 0:
        ref_raw[6] = denorm(float(gripper_cmd), 6)
    else:
        ref_raw[6] = denorm(0.0, 6)

    chunk = np.broadcast_to(ref_raw[None, :], (action_horizon, raw_action_dim)).astype(np.float32).copy()
    return chunk


# ---------------------------------------------------------------------------
# Command-source backends: stdin vs. HTTP server
# ---------------------------------------------------------------------------


class StdinBackend:
    """Blocks on the terminal for each direction command."""

    def __init__(self, default_key: str | None):
        self.default_key = default_key

    def start(self):  # noqa: D401 - trivial
        pass

    def wait_command(self, status: dict) -> str:
        hint = (
            "\n[FRS] direction? [w=forward s=back a=left d=right q=up e=down] "
            "[g=toggle gripper] [n=defer to policy] [r=reset env] "
        )
        if self.default_key:
            hint = hint.rstrip() + f" (enter uses '{self.default_key}') "
        hint += "> "
        try:
            raw = input(hint).strip().lower()
        except EOFError:
            raw = ""
        if not raw and self.default_key:
            raw = self.default_key
        return raw

    def update_frame(self, jpeg_bytes: bytes, status: dict) -> None:
        pass

    def stop(self) -> None:
        pass


_LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1"}


def _host_header_allowed(host_header: str | None, bind_host: str) -> bool:
    """True if an HTTP ``Host`` header names this machine directly.

    Accepts loopback names, the configured bind host, and IP literals (DNS rebinding
    needs a domain name, so literals are safe). Any port is accepted, so SSH forwards to
    a different local port keep working.
    """
    import ipaddress

    value = (host_header or "").strip().lower()
    if not value:
        return False
    if value.startswith("["):  # [IPv6]:port
        name = value[1 : value.find("]")] if "]" in value else value[1:]
    else:
        name = value.rsplit(":", 1)[0] if value.count(":") == 1 else value
    if name in _LOOPBACK_NAMES or name == (bind_host or "").strip().lower():
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


class WebBackend:
    """Serves a small HTTP control panel and reads commands from the browser.

    Frames and status are pushed from the server the instant they're ready --
    no polling. Frames go over an MJPEG (multipart/x-mixed-replace) stream that
    browsers render natively into an <img>. Status goes over Server-Sent Events.
    Both handlers block on a shared Condition and wake up on version bumps, so
    end-to-end lag is one wire-serialisation + one flush.

    Endpoints:
      GET  /             -> HTML control page.
      GET  /stream.mjpg  -> live MJPEG frame stream (server-push).
      GET  /events       -> SSE status stream (server-push).
      GET  /frame.jpg    -> latest snapshot (fallback if MJPEG blocked).
      POST /cmd          -> body '{"keys": "wg"}' (or "n"); enqueues a command.
    """

    HTML_PAGE = """<!doctype html>
<html><head><meta charset='utf-8'/><title>FRS control</title>
<style>
body { font-family: sans-serif; background:#111; color:#eee; margin:0; padding:16px; }
h2 { margin-top:0; }
img { image-rendering: pixelated; width: 896px; height: 448px; background:#000; border:1px solid #444; }
.row { display:flex; gap:24px; align-items:flex-start; flex-wrap:wrap; }
.panel { max-width: 520px; }
.btn { display:inline-block; padding:14px 18px; margin:4px; border-radius:8px;
       background:#2a2a2a; color:#eee; border:1px solid #555; font-size:18px; cursor:pointer;
       font-family:monospace; min-width:52px; text-align:center; user-select:none; }
.btn:hover { background:#3a3a3a; }
.btn.wide { min-width:140px; }
input.keys { width:100%; padding:8px; font-size:16px; background:#000; color:#0f0; border:1px solid #555;
             font-family:monospace; }
.small { font-size: 12px; color:#aaa; }
kbd { background:#333; padding:1px 6px; border-radius:4px; font-family:monospace; color:#fff; border:1px solid #555;}
#status { white-space: pre-wrap; background:#000; padding:8px; border:1px solid #333; min-height:60px; }
</style></head><body>
<h2>Flow Reversal Steering &mdash; LIBERO-90 control</h2>
<div class='row'>
  <div>
    <img id='frame' src='/stream.mjpg'
         onerror="this.onerror=null;this.src='/frame.jpg?t='+Date.now();
                  setInterval(()=>{this.src='/frame.jpg?t='+Date.now();}, 200);"/>
    <div class='small'>Live MJPEG server-push (falls back to polled JPEG if a proxy blocks multipart).
      <kbd>W/A/S/D</kbd> planar, <kbd>Q/E</kbd> up/down, <kbd>G</kbd> toggle gripper,
      <kbd>N</kbd> defer to base pi0, <kbd>R</kbd> reset env, <kbd>Enter</kbd> reuse last direction.
      Type <kbd>t&lt;id&gt;</kbd> (e.g. <code>t28</code>) in the keys box to switch task
      without reloading pi0.</div>
  </div>
  <div class='panel'>
    <div>
      <button class='btn' onclick="send('q')">Q up</button>
      <button class='btn' onclick="send('w')">W fwd</button>
      <button class='btn' onclick="send('e')">E down</button><br/>
      <button class='btn' onclick="send('a')">A left</button>
      <button class='btn' onclick="send('s')">S back</button>
      <button class='btn' onclick="send('d')">D right</button><br/>
      <button class='btn wide' onclick="send('g')">G toggle grip</button>
      <button class='btn wide' onclick="send('n')">N defer to pi0</button><br/>
      <button class='btn wide' onclick="send('r')">R reset env</button>
      <button class='btn wide' onclick="send('')">(reuse last)</button>
    </div>
    <p>Or type a key combo (e.g. <code>wg</code>, <code>sq</code>):</p>
    <input class='keys' id='keys' placeholder='keys, then Enter'/>
    <h3>Status</h3>
    <div id='status'>idle</div>
  </div>
</div>
<script>
const statusEl = document.getElementById('status');
const keysEl  = document.getElementById('keys');
async function send(k){
  try{
    const r = await fetch('/cmd', {method:'POST', headers:{'Content-Type':'application/json'},
                                    body: JSON.stringify({keys: k})});
    const j = await r.json(); statusEl.textContent = j.message || 'sent';
  }catch(e){ statusEl.textContent = 'error: '+e; }
}
keysEl.addEventListener('keydown', e => { if (e.key === 'Enter'){ send(keysEl.value); keysEl.value=''; }});
window.addEventListener('keydown', e => {
  if (document.activeElement === keysEl) return;
  const k = e.key.toLowerCase();
  if ('wasdqegnr'.includes(k)) { send(k); e.preventDefault(); }
  else if (k === 'enter')     { send(''); e.preventDefault(); }
});
function connectStatus(){
  const es = new EventSource('/events');
  es.onmessage = ev => {
    try{
      const j = JSON.parse(ev.data);
      statusEl.textContent = `step ${j.step}  awaiting=${j.awaiting}  done=${j.done}\n${j.message||''}`;
    }catch(e){}
  };
  es.onerror = () => { es.close(); setTimeout(connectStatus, 500); };
}
connectStatus();
</script></body></html>
"""

    def __init__(self, host: str, port: int, default_key: str | None):
        # Bind address of the control panel (default 127.0.0.1); see the --host flag.
        self.host = host
        self.port = port
        self.default_key = default_key
        self._cmd_q: queue.Queue[str] = queue.Queue()
        # Single Condition guards frame + status. update_frame (frame + status)
        # and wait_command (status) bump the version counters and notify_all();
        # handlers wait for their version to advance, then write.
        self._cv = threading.Condition()
        self._latest_jpeg: bytes = b""
        self._frame_version = 0
        self._status: dict = {"step": 0, "awaiting": False, "done": False, "message": "starting"}
        self._status_version = 0
        self._stopping = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _wait_for_frame(self, last_version: int, timeout: float = 5.0) -> tuple[int, bytes, bool]:
        """Block until frame_version > last_version or timeout / shutdown."""
        with self._cv:
            self._cv.wait_for(
                lambda: self._stopping or self._frame_version > last_version,
                timeout=timeout,
            )
            return self._frame_version, self._latest_jpeg, self._stopping

    def _wait_for_status(self, last_version: int, timeout: float = 15.0) -> tuple[int, dict, bool]:
        with self._cv:
            self._cv.wait_for(
                lambda: self._stopping or self._status_version > last_version,
                timeout=timeout,
            )
            return self._status_version, dict(self._status), self._stopping

    def _make_handler(backend: "WebBackend"):  # noqa: N805
        outer = backend

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                logging.getLogger("frs_web").debug("http " + fmt, *a)

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _host_allowed(self) -> bool:
                # DNS-rebinding guard: a page on another origin can make the browser send
                # requests to this port under its own domain name, so only accept Host headers
                # that name this machine directly (loopback names, the bind host, or an IP literal).
                if _host_header_allowed(self.headers.get("Host"), outer.host):
                    return True
                self.send_response(403); self.end_headers()
                return False

            def do_GET(self):  # noqa: N802
                if not self._host_allowed():
                    return
                if self.path == "/" or self.path.startswith("/?"):
                    self._send(200, outer.HTML_PAGE.encode(), "text/html")
                    return
                if self.path.startswith("/frame.jpg"):
                    with outer._cv:
                        buf = outer._latest_jpeg
                    if not buf:
                        self.send_response(503); self.end_headers(); return
                    self._send(200, buf, "image/jpeg")
                    return
                if self.path.startswith("/stream.mjpg"):
                    self._stream_mjpeg()
                    return
                if self.path.startswith("/events"):
                    self._stream_events()
                    return
                self.send_response(404); self.end_headers()

            def _stream_mjpeg(self):
                boundary = "frame"
                try:
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
                    self.end_headers()
                    last = -1
                    while True:
                        version, buf, stopping = outer._wait_for_frame(last)
                        if stopping:
                            return
                        if version == last or not buf:
                            # timeout with no new frame -- loop and wait again
                            continue
                        last = version
                        header = (
                            f"--{boundary}\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(buf)}\r\n\r\n"
                        ).encode()
                        self.wfile.write(header)
                        self.wfile.write(buf)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def _stream_events(self):
                try:
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    last = -1
                    # Push the current snapshot immediately so a new client is not stuck at "idle"
                    with outer._cv:
                        snapshot = dict(outer._status)
                        version = outer._status_version
                    self.wfile.write(("data: " + json.dumps(snapshot) + "\n\n").encode())
                    self.wfile.flush()
                    last = version
                    while True:
                        version, snap, stopping = outer._wait_for_status(last)
                        if stopping:
                            return
                        if version == last:
                            # heartbeat comment (proxies close idle SSE streams)
                            self.wfile.write(b": ping\n\n"); self.wfile.flush()
                            continue
                        last = version
                        self.wfile.write(("data: " + json.dumps(snap) + "\n\n").encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_POST(self):  # noqa: N802
                if not self._host_allowed():
                    return
                if self.path != "/cmd":
                    self.send_response(404); self.end_headers(); return
                # The panel always posts JSON. Requiring it makes cross-origin pages go through a
                # CORS preflight (which this server never approves) instead of a "simple" request.
                if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    self.send_response(415); self.end_headers(); return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = -1
                if not 0 <= length <= 4096:
                    self.send_response(400); self.end_headers(); return
                raw = self.rfile.read(length).decode(errors="ignore") if length else ""
                try:
                    payload = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    payload = raw
                keys = payload.get("keys", "") if isinstance(payload, dict) else payload
                outer._cmd_q.put(str(keys))
                self._send(200, json.dumps({"message": f"queued '{keys}'"}).encode(), "application/json")

        return Handler

    def start(self):
        Handler = WebBackend._make_handler(self)
        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logging.info(
            "FRS control panel listening on http://%s:%d  "
            "(SSH port-forward with: ssh -L %d:127.0.0.1:%d <remote-host>)",
            self.host, self.port, self.port, self.port,
        )
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            logging.warning(
                "The control panel has no authentication and is bound to %s, so anyone who can "
                "reach this port can view and control the session. Prefer --host 127.0.0.1 plus "
                "SSH port forwarding.",
                self.host,
            )

    def wait_command(self, status: dict) -> str:
        with self._cv:
            self._status = {**self._status, **status, "awaiting": True,
                            "message": "waiting for direction..."}
            self._status_version += 1
            self._cv.notify_all()
        raw = self._cmd_q.get()
        if not raw and self.default_key:
            raw = self.default_key
        with self._cv:
            self._status = {**self._status, "awaiting": False, "message": f"got '{raw}'"}
            self._status_version += 1
            self._cv.notify_all()
        return raw

    def update_frame(self, jpeg_bytes: bytes, status: dict) -> None:
        with self._cv:
            self._latest_jpeg = jpeg_bytes
            self._frame_version += 1
            self._status = {**self._status, **status}
            self._status_version += 1
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _reset_env_and_settle(env, init_states, episode_idx: int, num_steps_wait: int) -> dict:
    env.reset()
    obs = env.set_init_state(init_states[episode_idx])
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return obs


def _setup_task(suite, task_id: int, seed: int, episode_idx: int, num_steps_wait: int):
    """Open the env for a given task_id and settle it. pi0 is unaffected -- the
    task language is fed to pi0 as a prompt at inference time only, so switching
    tasks between trajectories does not re-initialize the policy.
    """
    task = suite.get_task(task_id)
    banner = f"  TASK {task_id}: {task.language}  "
    bar = "=" * len(banner)
    print(f"\n{bar}\n{banner}\n{bar}\n", flush=True)
    logging.info("Task %d: %s", task_id, task.language)
    init_states = suite.get_task_init_states(task_id)
    env = _get_libero_env(task, LIBERO_ENV_RESOLUTION, seed)
    obs = _reset_env_and_settle(env, init_states, episode_idx, num_steps_wait)
    return task, init_states, env, obs


def _next_episode_num(demo_dir: str | None, task_id: int) -> int:
    """Highest existing ``task{id}_ep{k}*`` index in ``demo_dir`` plus 1.

    Lets multi-session / multi-task collection resume without overwriting.
    Scans for ``.mp4`` and ``.npz`` artifacts so both video-only and demo-
    saving flows agree on the next slot.
    """
    if not demo_dir:
        return 0
    p = pathlib.Path(demo_dir)
    if not p.exists():
        return 0
    import re
    pat = re.compile(rf"^task{task_id}_ep(\d+)(?:_raw|_noise)?\.(?:mp4|npz)$")
    max_ep = -1
    for f in p.iterdir():
        m = pat.match(f.name)
        if m:
            max_ep = max(max_ep, int(m.group(1)))
    return max_ep + 1


def _save_demo(
    transitions: list,
    task_id: int,
    episode_num: int,
    demo_dir: str,
    pi0=None,
    flow_steps: int = 10,
    resize_size: int = 224,
    task_language: str = "",
    step_scale: float = 1.0,
    replan_steps: int = 10,
    raw_teleop: bool = False,
    episode_idx: int = 0,
    num_steps_wait: int = 10,
) -> None:
    """Persist a successful teleop episode as two artifacts.

    - ``task{id}_ep{k}_raw.npz``: obs/next_obs stacks, ``actions_7d`` (T, replan, 7),
      rewards, dones, ``discrete_idx`` (T,) for the coarse-action learners (AnchorQ /
      FRS Candidate-Q rebuilds its candidate bank from these via flow reversal).
    - ``task{id}_ep{k}_noise.npz``: same obs stacks + ``noise_mean`` (T, 32) obtained
      by mean-over-horizon of ``pi0.reverse_flow(obs, action_chunk)``. DSRL stores a
      flat (noise_dim,) per outer decision, so we reduce here rather than at load.

    ``transitions`` is a list of dicts with keys: obs, next_obs, action_chunk,
    reward, done, discrete_idx.
    """
    if not transitions:
        return
    pathlib.Path(demo_dir).mkdir(parents=True, exist_ok=True)
    stem = _demo_stem(task_id, episode_num)

    def _stack(key: str) -> np.ndarray | dict:
        vals = [t[key] for t in transitions]
        if isinstance(vals[0], dict):
            return {k: np.stack([v[k] for v in vals], axis=0) for k in vals[0].keys()
                    if isinstance(vals[0][k], np.ndarray)}
        return np.asarray(vals)

    raw_obs = _stack("obs")
    raw_next_obs = _stack("next_obs")
    # Metadata stamped in every artifact so the training-time loader can enforce
    # matching env config (discrete_step_scale, replan_steps) at startup.
    metadata = {
        "step_scale": np.asarray(float(step_scale), dtype=np.float32),
        "replan_steps": np.asarray(int(replan_steps), dtype=np.int64),
        "raw_teleop": np.asarray(bool(raw_teleop)),
        # LIBERO init_states index the demo was collected from + sim-settle
        # steps. apply_warmstart_demo_overrides uses num_steps_wait only to fill
        # an unset env.pin_init_num_steps_wait and never pins training resets
        # to episode_idx; pass env.pin_init_state_idx=<idx> to replay this scene.
        "episode_idx": np.asarray(int(episode_idx), dtype=np.int64),
        "num_steps_wait": np.asarray(int(num_steps_wait), dtype=np.int64),
        # Euler steps used for both live steering (reverse_flow at collection
        # time) and the offline reverse_flow that produces noise_mean below.
        # Different flow_steps -> different noise_mean distributions, so the
        # loader / training env should match this at replay time.
        "flow_steps": np.asarray(int(flow_steps), dtype=np.int64),
        # We step a bare OffScreenRenderEnv, so `rewards` below is LIBERO's
        # native reward (0, +1 on success) -- NOT the {-1, 0} that training sees
        # through LiberoPI0Wrapper. SerialRunner._warmstart_reward_offset shifts
        # it at load time; this key tells it which convention it's holding.
        "reward_convention": np.asarray("libero_raw"),
    }
    raw = {
        **{f"obs.{k}": v for k, v in raw_obs.items()},
        **{f"next_obs.{k}": v for k, v in raw_next_obs.items()},
        "actions_7d": np.stack([t["action_chunk"] for t in transitions], axis=0).astype(np.float32),
        "rewards": np.asarray([t["reward"] for t in transitions], dtype=np.float32),
        "dones": np.asarray([t["done"] for t in transitions], dtype=bool),
        "discrete_idx": np.asarray([t["discrete_idx"] for t in transitions], dtype=np.int64),
        "task_language": np.asarray(task_language),
        "task_id": np.asarray(task_id, dtype=np.int64),
        **metadata,
    }
    raw_path = pathlib.Path(demo_dir) / f"{stem}_raw.npz"
    np.savez_compressed(raw_path, **raw)
    logging.info("Saved raw demo (%d transitions) to %s", len(transitions), raw_path)

    if pi0 is None:
        return

    logging.info("Computing DSRL noise via pi0.reverse_flow for %d transitions...", len(transitions))
    noise_means: list[np.ndarray] = []
    for i, t in enumerate(transitions):
        pi0_obs = _pi0_obs(t["obs_raw"], task_language, resize=resize_size)
        noise_chunk = pi0.reverse_flow(pi0_obs, t["action_chunk"], num_steps=flow_steps)
        noise_chunk = np.asarray(noise_chunk, dtype=np.float32)  # (horizon, 32)
        noise_means.append(noise_chunk.mean(axis=0))
        if (i + 1) % 10 == 0:
            logging.info("  reversed %d / %d", i + 1, len(transitions))
    noise_out = {
        **{f"obs.{k}": v for k, v in raw_obs.items()},
        **{f"next_obs.{k}": v for k, v in raw_next_obs.items()},
        "noise_mean": np.stack(noise_means, axis=0).astype(np.float32),  # (T, 32)
        "rewards": raw["rewards"],
        "dones": raw["dones"],
        "task_language": raw["task_language"],
        "task_id": raw["task_id"],
        **metadata,
    }
    noise_path = pathlib.Path(demo_dir) / f"{stem}_noise.npz"
    np.savez_compressed(noise_path, **noise_out)
    logging.info("Saved DSRL noise demo to %s", noise_path)


def _demo_stem(task_id: int, episode_num: int) -> str:
    """Filename stem shared by demo npzs and rollout videos: ``task{id}_ep{k}``."""
    return f"task{task_id}_ep{episode_num}"


def _save_frames(
    frames: list,
    demo_dir: str | None,
    task_id: int,
    episode_num: int,
    success: bool,
) -> None:
    """Save a rollout video next to the demo artifacts under ``demo_dir``.

    Mirrors :func:`_save_demo`'s naming (``task{id}_ep{k}``) so the video for
    a successful episode lives alongside its ``_raw.npz`` / ``_noise.npz``.
    Only successful episodes are saved; failed / interrupted episodes are
    dropped to keep the demo dir aligned with the demos we actually train on.
    """
    if not demo_dir or not frames or not success:
        return
    path = pathlib.Path(demo_dir) / f"{_demo_stem(task_id, episode_num)}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=10)
    logging.info("Saved rollout video to %s", path)


def _encode_jpeg(rgb_uint8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    try:
        # imageio v3 API infers format from the `extension` kwarg.
        import imageio.v3 as iio
        iio.imwrite(buf, rgb_uint8, extension=".jpg", quality=85)
    except Exception:
        # Fallback to Pillow directly.
        from PIL import Image
        Image.fromarray(rgb_uint8).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading pi0 base policy from %s", args.pi0_checkpoint)
    import torch
    pi0 = Pi0Wrapper(args.pi0_checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    action_horizon = pi0.action_horizon
    logging.info("pi0 action_horizon = %d", action_horizon)

    suite = benchmark.get_benchmark_dict()["libero_90"]()
    current_task_id = int(args.task_id)
    task, init_states, env, obs = _setup_task(
        suite, current_task_id, args.seed, args.episode_idx, args.num_steps_wait
    )

    # Pull the LIBERO action quantile stats out of the loaded policy. The pipeline
    # inside pi0.reverse_flow will map raw x -> 2*(x-q01)/(q99-q01) - 1 (App. D.2
    # requires the reference to arrive at the model in normalized [-1, 1] units),
    # so we build reference chunks by inverting that transform.
    action_q01, action_q99 = _extract_libero_action_quantiles(pi0.policy)
    logging.info("LIBERO action q01=%s q99=%s", action_q01.tolist(), action_q99.tolist())

    if args.backend == "web":
        backend: StdinBackend | WebBackend = WebBackend(args.host, args.port, args.default_key)
    else:
        backend = StdinBackend(args.default_key)
    backend.start()

    def _push_current(step_: int, msg: str, done_: bool = False) -> None:
        """Snapshot the current sim frame and push it to the web UI.

        Shows agentview and wrist side by side. Both are vertical-flip only
        (matches LIBERO's video_utils.py and FRS Fig. 12), *not* the full
        180 deg rotation pi0.5-LIBERO's training preprocessing uses.
        """
        agent = np.ascontiguousarray(obs["agentview_image"][::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
        agent = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(agent, args.resize_size, args.resize_size)
        )
        wrist = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist, args.resize_size, args.resize_size)
        )
        frame = np.concatenate([agent, wrist], axis=1)
        backend.update_frame(
            _encode_jpeg(frame),
            status={"step": step_, "done": done_, "message": msg},
        )

    # JIT warmup -- the first call to sample_actions and flow_reverse each trigger
    # a compile that can take 30-60 s. Do them upfront with dummy inputs so the
    # interactive loop feels responsive and the browser doesn't sit on a stale frame.
    # In raw-teleop mode we still warm both paths: `defer` still runs sample_actions,
    # and reverse_flow is needed at demo-save time.
    _push_current(0, "compiling JAX kernels (one-time, may take ~60 s)...")
    logging.info("Warming JIT: sample_actions + flow_reverse ...")
    _warm_obs = _pi0_obs(obs, task.language, resize=args.resize_size)
    _ = pi0.infer(_warm_obs, noise=None)["actions"]
    _warm_ref = _make_reference_chunk(
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        gripper_cmd=0,
        action_horizon=action_horizon,
        step_scale=args.step_scale,
        action_q01=action_q01,
        action_q99=action_q99,
    )
    _warm_noise = pi0.reverse_flow(_warm_obs, _warm_ref, num_steps=args.flow_steps)
    _ = pi0.infer(_warm_obs, noise=np.asarray(_warm_noise, dtype=np.float32)[None, ...])["actions"]
    logging.info("JIT warmup complete.")
    _push_current(0, "ready -- send a direction")

    frames: list = []
    step = 0
    # Resume from the next free ``task{id}_ep{k}`` slot in the demo dir so
    # multi-session collection does not clobber existing artifacts.
    episode_num = _next_episode_num(args.demo_dir, current_task_id)
    if episode_num > 0:
        logging.info("Resuming task %d from ep%d (found existing demos)", current_task_id, episode_num)
    prev_direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)  # bias down to grasp
    # Latched gripper state, ±1 (open/closed). Toggled by 'g' presses. Used to
    # force the gripper channel of FRS-steered chunks so the operator's gripper
    # commands bypass flow reversal entirely (steering channels only). Deferred
    # ('n') chunks get it too, except in --raw-teleop mode, where they keep
    # pi0's gripper. Starts at -1 (open), which matches LIBERO's env init state.
    gripper_state = -1.0
    done = False
    episode_terminated = False  # success or max_steps -- wait for 'r' before stepping again
    demo_transitions: list = []  # per outer decision; flushed on success (if --record-demo)
    teleop_step_scale = float(args.step_scale)
    if args.raw_teleop:
        logging.info("Raw teleop mode: bypassing FRS. step_scale=%.3f (world units)", teleop_step_scale)

    try:
        while True:
            pi0_obs = _pi0_obs(obs, task.language, resize=args.resize_size)
            if not episode_terminated:
                # Human-oriented side-by-side (agentview | wrist), vertical flip only
                # to match the web UI + FRS paper Fig. 12 (see _push_current). This is
                # the video frame the operator wants to review, not pi0's 180-deg
                # rotated policy-input crop.
                _agent = np.ascontiguousarray(obs["agentview_image"][::-1])
                _wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                _agent = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(_agent, args.resize_size, args.resize_size)
                )
                _wrist = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(_wrist, args.resize_size, args.resize_size)
                )
                frames.append(np.concatenate([_agent, _wrist], axis=1))

            if episode_terminated:
                status_msg = (
                    f"episode {episode_num} finished (success={done}, steps={step}). "
                    "Press 'r' to reset and continue."
                )
            else:
                status_msg = f"awaiting direction (prompt: {task.language})"
            _push_current(step, status_msg, done_=bool(done))

            raw = backend.wait_command({"step": step})
            direction, grip, defer, reset, switch_task_id = _parse_key_sequence(raw)

            if switch_task_id is not None:
                # Save the in-flight video (if the episode succeeded) before we tear
                # the env down; the frame buffer belongs to the old task_id.
                _save_frames(frames, args.demo_dir, current_task_id, episode_num, success=bool(done))
                try:
                    env.close()
                except Exception:
                    logging.exception("env.close() raised on task switch")
                _push_current(step, f"switching to task {switch_task_id}...")
                try:
                    task, init_states, env, obs = _setup_task(
                        suite, int(switch_task_id), args.seed, args.episode_idx, args.num_steps_wait
                    )
                except Exception as exc:
                    logging.exception("Task switch failed: %s", exc)
                    _push_current(step, f"task switch failed: {exc}")
                    # Env is now closed; can't recover -- fall through to finally.
                    raise
                current_task_id = int(switch_task_id)
                step = 0
                episode_num = _next_episode_num(args.demo_dir, current_task_id)
                if episode_num > 0:
                    logging.info("Resuming task %d from ep%d", current_task_id, episode_num)
                print(f"\n>>> switched | task {current_task_id} ep {episode_num}: {task.language}\n", flush=True)
                prev_direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                gripper_state = -1.0
                demo_transitions = []
                done = False
                episode_terminated = False
                frames = []
                _push_current(step, f"task {current_task_id} loaded -- send a direction")
                continue

            if reset:
                logging.info("Resetting env at step %d", step)
                _push_current(step, "resetting env...")
                _save_frames(frames, args.demo_dir, current_task_id, episode_num, success=bool(done))
                try:
                    obs = _reset_env_and_settle(env, init_states, args.episode_idx, args.num_steps_wait)
                except Exception as exc:
                    logging.exception("Env reset failed: %s", exc)
                    _push_current(step, f"reset failed: {exc}")
                    continue
                step = 0
                # Bump only when the just-finished episode wrote artifacts; otherwise
                # reuse the slot so a failed attempt does not burn ep numbers.
                if done:
                    episode_num += 1
                print(f"\n>>> ep {episode_num} | task {current_task_id}: {task.language}\n", flush=True)
                prev_direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                gripper_state = -1.0
                demo_transitions = []
                done = False
                episode_terminated = False
                frames = []
                _push_current(step, "reset done -- send a direction")
                continue

            if episode_terminated:
                # Only 'r' progresses; ignore other keys but keep pushing frames.
                _push_current(step, "episode ended -- press 'r' to reset", done_=bool(done))
                continue

            # Cache raw obs before stepping so we can record the transition.
            obs_before = obs
            pi0_obs_before = pi0_obs
            used_defer = False

            # ---- Gripper-toggle sub-step ----
            # If the operator pressed 'g' this submission, execute a dedicated
            # zero-motion toggle chunk *before* any motion chunk and record it
            # as its own outer decision with discrete_idx=7 (the demo layout is
            # 0=defer, 1..6=cardinals, 7=gripper toggle). AnchorQ's candidate
            # bank has no toggle row, so SerialRunner._rebuild_demo_candidate_banks
            # drops these transitions when it loads the demo.
            if grip == 1:
                gripper_state = -gripper_state
                logging.info("Gripper toggled -> %+.0f (idx=7 chunk)", gripper_state)
                toggle_chunk = np.zeros((int(args.replan_steps), 7), dtype=np.float32)
                toggle_chunk[:, 6] = float(gripper_state)
                exec_len_g = min(int(args.replan_steps), toggle_chunk.shape[0])
                last_reward_g = 0.0
                try:
                    for i in range(exec_len_g):
                        obs, reward, done, info = env.step(toggle_chunk[i].tolist())
                        last_reward_g = float(reward)
                        step += 1
                        _push_current(step, f"gripper toggle chunk step {i + 1}/{exec_len_g}", done_=bool(done))
                        if done or step >= args.max_steps:
                            break
                except Exception as exc:
                    logging.exception("Env step failed (gripper toggle): %s", exc)
                    _push_current(step, f"env step error: {exc}")
                    episode_terminated = True
                    continue

                if args.record_demo:
                    next_pi0_obs_g = _pi0_obs(obs, task.language, resize=args.resize_size)
                    demo_transitions.append({
                        "obs": {
                            "image": pi0_obs_before["observation/image"],
                            "wrist_image": pi0_obs_before["observation/wrist_image"],
                            "state": pi0_obs_before["observation/state"],
                        },
                        "next_obs": {
                            "image": next_pi0_obs_g["observation/image"],
                            "wrist_image": next_pi0_obs_g["observation/wrist_image"],
                            "state": next_pi0_obs_g["observation/state"],
                        },
                        "obs_raw": obs_before,
                        "action_chunk": toggle_chunk,
                        "reward": last_reward_g,
                        "done": bool(done),
                        "discrete_idx": 7,
                    })

                if done:
                    logging.info("SUCCESS at step %d (during gripper toggle)", step)
                    _push_current(step, "SUCCESS -- press 'r' to reset for another episode", done_=True)
                    episode_terminated = True
                    if args.record_demo:
                        try:
                            _save_demo(
                                demo_transitions,
                                task_id=current_task_id,
                                episode_num=episode_num,
                                demo_dir=args.demo_dir,
                                pi0=pi0,
                                flow_steps=args.flow_steps,
                                resize_size=args.resize_size,
                                task_language=task.language,
                                step_scale=float(args.step_scale),
                                replan_steps=int(args.replan_steps),
                                raw_teleop=bool(args.raw_teleop),
                                episode_idx=int(args.episode_idx),
                                num_steps_wait=int(args.num_steps_wait),
                            )
                        except Exception as exc:
                            logging.exception("Demo save failed: %s", exc)
                    continue
                if step >= args.max_steps:
                    logging.info("Max steps reached after gripper toggle (%d)", step)
                    _push_current(step, "max steps reached -- press 'r' to reset", done_=False)
                    episode_terminated = True
                    continue

                # If the operator only pressed 'g' (no direction, no 'n'),
                # this outer decision is done -- wait for the next input.
                if not defer and direction is None:
                    continue

                # Otherwise the motion chunk still needs to run. Refresh cached
                # obs (both raw and preprocessed) so the recorded transition
                # matches the state right AFTER the toggle finished.
                obs_before = obs
                pi0_obs_before = _pi0_obs(obs, task.language, resize=args.resize_size)

            try:
                if args.raw_teleop:
                    # Pure teleop: no FRS, no pi0 inference. Each key builds a
                    # tiled raw 7-D delta-EE chunk. Rotations = 0 (App. D.1),
                    # gripper latched at gripper_state (toggled by 'g').
                    if defer:
                        logging.info("Deferring to base pi0 (no steering) [raw-teleop mode].")
                        _push_current(step, "deferring to base pi0, sampling...")
                        action_chunk_out = pi0.infer(pi0_obs, noise=None)["actions"]
                        if hasattr(action_chunk_out, "shape") and action_chunk_out.ndim == 3:
                            action_chunk_out = action_chunk_out[0]
                        action_chunk = np.asarray(action_chunk_out, dtype=np.float32)
                        used_defer = True
                    else:
                        if direction is None:
                            direction = prev_direction
                        prev_direction = direction
                        action_chunk = _make_raw_teleop_chunk(
                            direction=direction,
                            gripper_state=gripper_state,
                            replan_steps=args.replan_steps,
                            step_scale=teleop_step_scale,
                        )
                        logging.info(
                            "Raw teleop: dir=%s gripper=%+.0f step_scale=%.3f",
                            np.round(direction, 2).tolist(), gripper_state, teleop_step_scale,
                        )
                elif defer or (direction is None and grip == 0 and args.backend == "stdin" and not args.non_interactive):
                    logging.info("Deferring to base pi0 (no steering).")
                    _push_current(step, "deferring to base pi0, sampling...")
                    action_chunk_out = pi0.infer(pi0_obs, noise=None)["actions"]
                    if hasattr(action_chunk_out, "shape") and action_chunk_out.ndim == 3:
                        action_chunk_out = action_chunk_out[0]
                    action_chunk = np.asarray(action_chunk_out, dtype=np.float32)
                    # Force the gripper channel to the operator's latched state,
                    # as for the FRS-steered chunks below, so deferring to pi0
                    # never overrides the operator's gripper command.
                    action_chunk[:, 6] = float(gripper_state)
                    used_defer = True
                else:
                    if direction is None:
                        direction = prev_direction
                    prev_direction = direction

                    # Zero the gripper channel of the reference: we're going to
                    # overwrite pi0's gripper output with the latched state
                    # after denoising, so the ref only encodes translation.
                    a_ref = _make_reference_chunk(
                        direction=direction,
                        gripper_cmd=0,
                        action_horizon=action_horizon,
                        step_scale=args.step_scale,
                        action_q01=action_q01,
                        action_q99=action_q99,
                    )
                    logging.info(
                        "FRS: dir=%s gripper_override=%+.0f step_scale=%.2f -> reversing %d steps",
                        np.round(direction, 2).tolist(), gripper_state, args.step_scale, args.flow_steps,
                    )
                    _push_current(step, f"FRS reversing (dir={np.round(direction, 2).tolist()}, gripper={gripper_state:+.0f})")
                    noise = pi0.reverse_flow(pi0_obs, a_ref, num_steps=args.flow_steps)
                    _push_current(step, "FRS denoising...")
                    # reverse_flow returns (action_horizon, action_dim) for a single obs.
                    # Pi0Wrapper.infer's noise-shape logic treats a 2D array as (batch, dim)
                    # and repeats along the horizon axis, so we add an explicit batch dim
                    # to hand it a full (1, horizon, action_dim) chunk instead.
                    noise = np.asarray(noise, dtype=np.float32)[None, ...]
                    action_chunk_out = pi0.infer(pi0_obs, noise=noise)["actions"]
                    if hasattr(action_chunk_out, "shape") and action_chunk_out.ndim == 3:
                        action_chunk_out = action_chunk_out[0]
                    action_chunk = np.asarray(action_chunk_out, dtype=np.float32)
                    # Force the gripper channel to the operator's latched state,
                    # bypassing pi0's gripper output for this outer decision.
                    action_chunk[:, 6] = float(gripper_state)
            except Exception as exc:
                logging.exception("Policy inference failed: %s", exc)
                _push_current(step, f"inference error: {exc}")
                continue

            exec_len = min(args.replan_steps, len(action_chunk))
            last_reward = 0.0
            executed_chunk = action_chunk[:exec_len].astype(np.float32).copy()
            try:
                for i in range(exec_len):
                    obs, reward, done, info = env.step(action_chunk[i].tolist())
                    last_reward = float(reward)
                    step += 1
                    _push_current(step, f"executing chunk step {i + 1}/{exec_len}", done_=bool(done))
                    if done or step >= args.max_steps:
                        break
            except Exception as exc:
                logging.exception("Env step failed: %s", exc)
                _push_current(step, f"env step error: {exc}")
                episode_terminated = True
                continue

            if args.record_demo:
                # Pad short chunks (only happens when env terminated mid-chunk).
                if executed_chunk.shape[0] < args.replan_steps:
                    pad = np.tile(executed_chunk[-1:], (args.replan_steps - executed_chunk.shape[0], 1))
                    executed_chunk = np.concatenate([executed_chunk, pad], axis=0)
                next_pi0_obs = _pi0_obs(obs, task.language, resize=args.resize_size)
                demo_transitions.append({
                    "obs": {
                        "image": pi0_obs_before["observation/image"],
                        "wrist_image": pi0_obs_before["observation/wrist_image"],
                        "state": pi0_obs_before["observation/state"],
                    },
                    "next_obs": {
                        "image": next_pi0_obs["observation/image"],
                        "wrist_image": next_pi0_obs["observation/wrist_image"],
                        "state": next_pi0_obs["observation/state"],
                    },
                    "obs_raw": obs_before,  # kept only in-memory; used for reverse_flow at save time
                    "action_chunk": executed_chunk,
                    "reward": last_reward,
                    "done": bool(done),
                    "discrete_idx": (0 if used_defer else _direction_to_discrete_idx(direction)),
                })

            if done:
                logging.info("SUCCESS at step %d", step)
                _push_current(step, "SUCCESS -- press 'r' to reset for another episode", done_=True)
                episode_terminated = True
                if args.record_demo:
                    try:
                        _save_demo(
                            demo_transitions,
                            task_id=current_task_id,
                            episode_num=episode_num,
                            demo_dir=args.demo_dir,
                            pi0=pi0,
                            flow_steps=args.flow_steps,
                            resize_size=args.resize_size,
                            task_language=task.language,
                            step_scale=float(args.step_scale),
                            replan_steps=int(args.replan_steps),
                            raw_teleop=bool(args.raw_teleop),
                            episode_idx=int(args.episode_idx),
                            num_steps_wait=int(args.num_steps_wait),
                        )
                    except Exception as exc:
                        logging.exception("Demo save failed: %s", exc)
                        _push_current(step, f"demo save error: {exc}", done_=True)
            elif step >= args.max_steps:
                logging.info("Max steps reached (%d)", step)
                _push_current(step, "max steps reached -- press 'r' to reset", done_=False)
                episode_terminated = True
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    finally:
        _save_frames(frames, args.demo_dir, current_task_id, episode_num, success=bool(done))
        try:
            env.close()
        except Exception:
            logging.exception("env.close() raised")
        backend.stop()
        logging.info("Session complete: last_success=%s steps=%d episodes=%d",
                     done, step, episode_num + 1)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pi0-checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero",
                   help="Base flow VLA checkpoint: a gs:// URL or a local directory. "
                        "Defaults to pi0.5-LIBERO to match the FRS paper (Sec. 5.1, App. B.2).")
    p.add_argument("--task-id", type=int, default=FRS_DEFAULT_TASK_ID,
                   help="libero_90 task index (default 3 = 'put the butter at the back in the top drawer of "
                        "the cabinet and close it', a hard-10 task; 13 = 'put the black bowl at the front on "
                        "the plate' is the FRS Fig. 12(a) illustrative example).")
    p.add_argument("--episode-idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--num-steps-wait", type=int, default=10, help="Sim settle steps at reset.")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--replan-steps", type=int, default=10,
                   help="Chunk execution horizon = 10 (FRS App. E.1: execute the first 10 actions of each "
                        "predicted chunk before replanning).")
    p.add_argument("--flow-steps", type=int, default=10,
                   help="Number of Euler integration steps for reversal and denoising (App. C.5: 10 steps of size h=0.1).")
    p.add_argument("--step-scale", type=float, default=1.0,
                   help="Reference-action magnitude in **normalized** action space (App. D.2: +1 "
                        "means the maximum delta recorded in norm stats, -1 the minimum, 0 the "
                        "midpoint). Values close to 1.0 push toward the coarse cardinal action; "
                        "smaller values give a gentler steer.")
    p.add_argument("--resize-size", type=int, default=224,
                   help="Image side length for the pi0.5 VLA (fixed at 224 by the siglip image tower). "
                        "Note: FRS Table 1's 'Image resize=84' refers to the small noise-policy actor's "
                        "input, not the VLA.")
    p.add_argument("--default-key", default=None,
                   help="If set, this key sequence is used whenever the user presses Enter with no input.")
    p.add_argument("--non-interactive", action="store_true",
                   help="[stdin backend] Empty input reuses the previous direction instead of deferring to pi0.")
    p.add_argument("--backend", choices=["stdin", "web"], default="web",
                   help="Where to read direction commands from. 'web' serves a browser control panel.")
    p.add_argument("--host", default="127.0.0.1",
                   help="Web backend bind address. The control panel is unauthenticated, so the default "
                        "is loopback only; for a remote machine use SSH port forwarding "
                        "(ssh -L 8000:127.0.0.1:8000 <remote-host>) rather than a public address.")
    p.add_argument("--port", type=int, default=8000, help="Web backend port.")
    p.add_argument("--raw-teleop", action="store_true",
                   help="Bypass FRS: each key builds a tiled 7-D delta-EE chunk and executes it directly. "
                        "Uses --step-scale for the raw delta magnitude. Gripper toggled with 'g'.")
    p.add_argument("--record-demo", action="store_true",
                   help="Record every executed chunk. On success, save two npz artifacts under --demo-dir "
                        "for warm-starting training: <stem>_raw.npz (AnchorQ / FRS Candidate-Q) and "
                        "<stem>_noise.npz (pre-reversed noise, DSRL).")
    p.add_argument("--demo-dir", default="outputs/frs_mwe/demos",
                   help="Where to write demo npz files (created if missing).")
    return p.parse_args()


if __name__ == "__main__":
    run(_parse_args())
