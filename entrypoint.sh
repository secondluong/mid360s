#!/bin/bash
# Container entrypoint for the MyView Lidar ROS bridge (T6 + Mid-360).
#
# Boot-order agnostic flow:
#   1. Wait for WiFi (LAN), apply 3-way route split.
#   2. roscore + on-board viewer + MyView relay supervisor (never blocks
#      on MyView; the settings page at :8080 decides where to push).
#   3. Wait for Mid-360 + route verify.
#   4. Start roslaunch, settle, restart stack.
#   5. Network watchdog.

set -euo pipefail

ROS_DISTRO="${ROS_DISTRO:-noetic}"
CATKIN_WS="${CATKIN_WS:-/opt/catkin_ws}"
RELAY_DIR="${RELAY_DIR:-/opt/myview-relay/relay}"
VIEWER_DIR="${VIEWER_DIR:-/opt/myview-relay/local_viewer}"
SCRIPTS_DIR="${SCRIPTS_DIR:-/opt/myview-relay/scripts}"
CONFIG_DIR="${CONFIG_DIR:-/opt/myview-relay/config}"
LAUNCH_FILE="${LAUNCH_DIR:-/opt/myview-relay/launch}/bringup.launch"
LIVOX_CONFIG_PATH="${LIVOX_CONFIG_PATH:-/tmp/myview-MID360_config.json}"
export CONFIG_DIR
export LIVOX_CONFIG_PATH

# shellcheck source=net-common.sh
source "${SCRIPTS_DIR}/net-common.sh"
require_ip_or_exit

LIDAR_IP="${LIDAR_IP:-192.168.1.12}"
# The :8080 settings page overrides .env; saving a new lidar IP there
# restarts the container so everything below picks it up.
LIDAR_IP="$(python3 "${SCRIPTS_DIR}/myview_settings.py" lidar-ip 2>/dev/null || echo "${LIDAR_IP}")"
PC_IP="${PC_IP:-192.168.1.50}"
export LIDAR_IP PC_IP
IMU_TOPIC="${RELAY_IMU_TOPIC:-/livox/imu}"
DRIVER_CLOUD_TOPIC="${DRIVER_CLOUD_TOPIC:-/livox/lidar}"
CLOUD_TOPIC="${DRIVER_CLOUD_TOPIC}"
ODOM_TOPIC="${RELAY_ODOM_TOPIC:-/pointlio/odom}"
LAN_IF="${LAN_INTERFACE:-auto}"
WAN_IF="${WAN_INTERFACE:-auto}"
MYVIEW_VIA="${MYVIEW_VIA:-wifi-first}"
export MYVIEW_VIA SCRIPTS_DIR
DRIVER_NODE="${DRIVER_NODE:-/livox_lidar_publisher2}"
LIO_NODE="${LIO_NODE:-/laserMapping}"
# Viewer and relay stay on the A55 cores; Point-LIO gets the A76s (LIO_CPUS).
AUX_CPUS="${AUX_CPUS:-0-3}"
# In service nothing is recorded. The test data are the raw lidar + IMU as
# rosbags (record_supervisor) and what the lift detector was fed (map_frame.py's
# RideLog), for scripts/replay-walk.sh and replay_ride.py. They are recorded
# while the :8080 settings page's "测试数据记录" is ticked: it writes 1 or 0 to
# RECORD_TEST_FLAG, and both follow that within seconds, nothing restarted.
# Until the box has been touched, RECORD_TEST of config/common.env says whether.
export RECORD_TEST="${RECORD_TEST:-false}"
export LIDAR_BAG_DIR="${LIDAR_BAG_DIR:-/var/lib/myview-relay/bags}"
export RECORD_TEST_LOG_DIR="${ELEVATOR_LOG_DIR:-/var/lib/myview-relay/elevator-log}"
export RECORD_TEST_FLAG="${MYVIEW_SETTINGS_DIR:-/var/lib/myview-relay/settings}/record-test"
unset ELEVATOR_LOG_DIR      # map_frame.py would log whatever the box says
record_wanted() {
  case "$(cat "${RECORD_TEST_FLAG}" 2>/dev/null || true)" in
    1) return 0 ;;
    0) return 1 ;;
  esac
  [ "${RECORD_TEST}" = "true" ]
}
if record_wanted; then
  echo "[entrypoint] test data: recording to ${LIDAR_BAG_DIR} and ${RECORD_TEST_LOG_DIR}"
else
  echo "[entrypoint] test data: not recording (settings page: 测试数据记录)"
fi
# Lift rides: Point-LIO publishes under /pointlio/raw and map_frame.py turns
# that into ODOM_TOPIC / the registered cloud, one map across floors.
# watch = detect and log only; true = act on it. Off until proven in a real lift.
ELEVATOR_GUARD="${ELEVATOR_GUARD:-false}"
export ELEVATOR_GUARD
if [ "${ELEVATOR_GUARD}" != "false" ]; then
  export LIO_ODOM_OUT="/pointlio/raw/odom"
  export LIO_CLOUD_OUT="/pointlio/raw/cloud_registered"
fi
# With ELEVATOR_GUARD=true, a Point-LIO that restarts in mid-walk (diverged,
# out of memory, crashed, Mid-360 unplugged) goes on in the same map instead
# of starting a new one, which makes MyView clear what it has drawn.
MAP_KEEP_ON_RESTART="${MAP_KEEP_ON_RESTART:-true}"
export MAP_KEEP_ON_RESTART
# A Point-LIO started in mid-walk takes half a second of a walker's
# accelerations for "down" and slides about for minutes after. lio_imu.py
# stands between the IMU and Point-LIO and hands it gravity alone while it
# starts. On wherever such a restart is carried over, unless set to false.
if [ "${ELEVATOR_GUARD}" = "true" ] && [ "${MAP_KEEP_ON_RESTART}" != "false" ]; then
  LIO_SEED_GRAVITY="${LIO_SEED_GRAVITY:-true}"
else
  LIO_SEED_GRAVITY="${LIO_SEED_GRAVITY:-false}"
fi
if [ "${LIO_SEED_GRAVITY}" = "true" ]; then
  export LIO_IMU_IN="${LIO_IMU_IN:-/pointlio/imu}"
fi
# What this container was started with: config/common.env comes with the code,
# and a board whose lifts or walls do nothing mostly has these otherwise.
echo "[entrypoint] settings: ELEVATOR_GUARD=${ELEVATOR_GUARD} MAP_KEEP_ON_RESTART=${MAP_KEEP_ON_RESTART}" \
  "LIO_SEED_GRAVITY=${LIO_SEED_GRAVITY} WALL_MAP=${WALL_MAP:-true} WALLS_TO_MYVIEW=${WALLS_TO_MYVIEW:-false}" \
  "MAP_TUNNEL_HOLD=${MAP_TUNNEL_HOLD:-true} MAP_STRIDE_M=${MAP_STRIDE_M:-0.70}"

LIDAR_WAIT_TIMEOUT_S="${LIDAR_WAIT_TIMEOUT_S:-0}"
LAN_WAIT_TIMEOUT_S="${LAN_WAIT_TIMEOUT_S:-30}"
TOPIC_WAIT_TIMEOUT_S="${TOPIC_WAIT_TIMEOUT_S:-120}"
LIDAR_UDP_WARMUP_S="${LIDAR_UDP_WARMUP_S:-5}"
LIDAR_CONCURRENT_WARMUP_S="${LIDAR_CONCURRENT_WARMUP_S:-10}"
LIDAR_ROUTE_RETRY_S="${LIDAR_ROUTE_RETRY_S:-30}"
LINK_SETTLE_S="${LINK_SETTLE_S:-2}"
IMU_SETTLE_S="${IMU_SETTLE_S:-8}"
LIO_RESTART_ON_READY="${LIO_RESTART_ON_READY:-true}"
RELAY_START_EARLY="${RELAY_START_EARLY:-true}"
LOCAL_VIEWER="${LOCAL_VIEWER:-true}"
RELAY_SUPERVISOR_INTERVAL_S="${RELAY_SUPERVISOR_INTERVAL_S:-3}"
LIDAR_WATCHDOG_INTERVAL_S="${LIDAR_WATCHDOG_INTERVAL_S:-5}"
FIX_ROUTES="${FIX_ROUTES:-true}"
ROUTE_FIX_INTERVAL_S="${ROUTE_FIX_INTERVAL_S:-5}"
BOOT_ROUTE_GUARD_S="${BOOT_ROUTE_GUARD_S:-120}"
BOOT_ROUTE_GUARD_INTERVAL_S="${BOOT_ROUTE_GUARD_INTERVAL_S:-1}"
LIDAR_DOWN_THRESHOLD="${LIDAR_DOWN_THRESHOLD:-3}"
LIDAR_UP_THRESHOLD="${LIDAR_UP_THRESHOLD:-2}"
LIDAR_IF="${LIDAR_INTERFACE:-eth0}"

LINK_MON_PID=""
ROUTE_GUARD_PID=""

refresh_ifaces() {
  local detected=""
  if [ "${LIDAR_INTERFACE:-auto}" = "auto" ] || [ -z "${LIDAR_IF}" ] || [ "${LIDAR_IF}" = "auto" ]; then
    if detected="$(detect_lidar_interface)"; then
      LIDAR_IF="${detected}"
    fi
  fi
  if [ "${LAN_INTERFACE:-auto}" = "auto" ] || [ -z "${LAN_IF}" ] || [ "${LAN_IF}" = "auto" ]; then
    if detected="$(detect_lan_interface)"; then
      export_lan_interface "${detected}"
      LAN_IF="${detected}"
    fi
  fi
  if [ "${WAN_INTERFACE:-auto}" = "auto" ] || [ -z "${WAN_IF}" ] || [ "${WAN_IF}" = "auto" ]; then
    if detected="$(detect_wan_interface)"; then
      export_wan_interface "${detected}"
      WAN_IF="${detected}"
    fi
  fi
}

expected_myview_if() {
  local host via
  host="$(myview_host || true)"
  via="$(myview_via_role "${host}")"
  if [ "${via}" = "lan" ]; then
    echo "${LAN_IF}"
  else
    echo "${WAN_IF}"
  fi
}

link_monitor() {
  echo "[linkmon] watching ${LIDAR_IF} + ${LAN_IF:-wifi} + ${WAN_IF:-4g} carrier changes"
  _ip monitor link 2>/dev/null | while read -r line; do
    if echo "${line}" | grep -qE "${LIDAR_IF}.*UP|${LIDAR_IF}.*LOWER_UP"; then
      echo "[linkmon] ${LIDAR_IF} link up — burst route fix"
      local _
      for _ in 1 2 3 4 5 6 7 8; do
        refresh_ifaces
        apply_routes true
        sleep 1
      done
    else
      refresh_ifaces
      apply_routes true
    fi
  done
}

start_link_monitor() {
  if [ -n "${LINK_MON_PID}" ] && kill -0 "${LINK_MON_PID}" 2>/dev/null; then
    return 0
  fi
  link_monitor &
  LINK_MON_PID=$!
}

boot_route_guard() {
  local end
  end=$(( $(date +%s) + BOOT_ROUTE_GUARD_S ))
  echo "[route-guard] active ${BOOT_ROUTE_GUARD_S}s"
  while [ "$(date +%s)" -lt "${end}" ]; do
    refresh_ifaces
    apply_routes true
    if ! myview_route_ok; then
      log_myview_route_status
    fi
    sleep "${BOOT_ROUTE_GUARD_INTERVAL_S}"
  done
  echo "[route-guard] done"
}

start_boot_route_guard() {
  if [ -n "${ROUTE_GUARD_PID}" ] && kill -0 "${ROUTE_GUARD_PID}" 2>/dev/null; then
    return 0
  fi
  boot_route_guard &
  ROUTE_GUARD_PID=$!
}
RELAY_PID=""
RELAY_SUP_PID=""
VIEWER_PID=""
ROSCORE_PID=""
LAUNCH_PID=""
WATCHDOG_PID=""
MEM_GUARD_PID=""
LIO_GUARD_PID=""
MAP_FRAME_PID=""
LIO_IMU_PID=""
WALL_MAP_PID=""
BAG_PID=""
RECORD_SUP_PID=""
_LAST_ROUTE_FIX=0
CONTAINER_START=$(date +%s)
CONCURRENT_BOOT=0

export ROS_MASTER_URI="${ROS_MASTER_URI:-http://localhost:11311}"

source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${CATKIN_WS}/devel/setup.bash"

myview_host() {
  local MYVIEW_HOST="" MYVIEW_PORT="" MYVIEW_ENABLED="" MYVIEW_SERVER_URL="" MYVIEW_PUSH="" LIDAR_IP=""
  eval "$(python3 "${SCRIPTS_DIR}/myview_settings.py" shell 2>/dev/null || true)"
  echo "${MYVIEW_HOST}"
}

legacy_myview_via() {
  case "${MYVIEW_VIA}" in
    wan|WAN|lan|LAN|auto) return 0 ;;
  esac
  return 1
}

apply_routes() {
  local force="${1:-false}" now elapsed
  if [ "${FIX_ROUTES}" != "true" ] || [ ! -x "${SCRIPTS_DIR}/fix-routes.sh" ]; then
    return 0
  fi
  now=$(date +%s)
  elapsed=$((now - _LAST_ROUTE_FIX))
  if [ "${force}" != "true" ] && [ "${_LAST_ROUTE_FIX}" -gt 0 ] && [ "${elapsed}" -lt "${ROUTE_FIX_INTERVAL_S}" ]; then
    return 0
  fi
  _LAST_ROUTE_FIX="${now}"
  "${SCRIPTS_DIR}/fix-routes.sh" || echo "[entrypoint] WARN: fix-routes failed"
}

ping_lidar() {
  if ! iface_has_pc_ip "${LIDAR_IF}" "${PC_IP}"; then
    return 1
  fi
  if iface_exists "${LIDAR_IF}"; then
    ping -I "${LIDAR_IF}" -c1 -W2 "${LIDAR_IP}" >/dev/null 2>&1 && return 0
  fi
  ping -c1 -W2 "${LIDAR_IP}" >/dev/null 2>&1
}

lidar_ready() {
  iface_has_pc_ip "${LIDAR_IF}" "${PC_IP}" && lidar_route_ok "${LIDAR_IP}" "${LIDAR_IF}" && ping_lidar
}

log_lidar_route_status() {
  local dev
  dev="$(route_dev_for "${LIDAR_IP}" 2>/dev/null || true)"
  if [ -n "${dev}" ] && [ "${dev}" != "${LIDAR_IF}" ]; then
    echo "[entrypoint] WARN: Mid-360 route via ${dev}, need ${LIDAR_IF} (SDK UDP will fail)"
  elif ! iface_has_pc_ip "${LIDAR_IF}" "${PC_IP}"; then
    echo "[entrypoint] WARN: ${LIDAR_IF} has no ${PC_IP} yet — check lidar ethernet static IP"
  fi
}

myview_route_ok() {
  local host dev expect
  # wifi-first: fix-routes.sh picks and pins the uplink itself.
  legacy_myview_via || return 0
  host="$(myview_host || true)"
  if [ -z "${host}" ]; then
    return 0
  fi
  expect="$(expected_myview_if)"
  if [ -z "${expect}" ]; then
    return 1
  fi
  # DNS names ride the 4G default route; having WAN IPv4 is enough.
  if [ "$(myview_via_role "${host}")" = "wan" ] && ! echo "${host}" | grep -qE '^[0-9.]+$'; then
    iface_has_ipv4 "${expect}" && return 0
  fi
  dev="$(route_dev_for "${host}" 2>/dev/null || true)"
  [ -n "${dev}" ] && [ "${dev}" = "${expect}" ]
}

log_myview_route_status() {
  local host dev expect
  legacy_myview_via || return 0
  host="$(myview_host || true)"
  expect="$(expected_myview_if)"
  dev="$(route_dev_for "${host}" 2>/dev/null || true)"
  if [ -n "${host}" ] && [ -n "${dev}" ] && [ -n "${expect}" ] && [ "${dev}" != "${expect}" ]; then
    echo "[entrypoint] WARN: MyView route via ${dev}, need ${expect} ($(myview_via_role "${host}"))"
  fi
}

wait_for_lidar_route() {
  echo "[entrypoint] verifying Mid-360 SDK route via ${LIDAR_IF}…"
  local attempt=0
  while [ "${attempt}" -lt "${LIDAR_ROUTE_RETRY_S}" ]; do
    apply_routes true
    if lidar_ready; then
      echo "[entrypoint] Mid-360 route verified"
      return 0
    fi
    if [ $((attempt % 5)) -eq 0 ]; then
      log_lidar_route_status
    fi
    attempt=$((attempt + 1))
    sleep 1
  done
  log_lidar_route_status
  echo "[entrypoint] WARN: Mid-360 route not verified after ${LIDAR_ROUTE_RETRY_S}s — continuing (watchdog will retry)"
  return 0
}

launch_alive() {
  [ -n "${LAUNCH_PID}" ] && kill -0 "${LAUNCH_PID}" 2>/dev/null
}

roscore_alive() {
  rostopic list >/dev/null 2>&1
}

start_roscore() {
  if roscore_alive; then
    return 0
  fi
  echo "[entrypoint] starting roscore (for early MyView relay)…"
  roscore &
  ROSCORE_PID=$!
  local attempt
  for attempt in $(seq 1 30); do
    if roscore_alive; then
      echo "[entrypoint] roscore is up (attempt ${attempt})"
      return 0
    fi
    sleep 1
  done
  echo "[entrypoint] timed out waiting for roscore"
  return 1
}

wait_for_lan() {
  local attempt=0 detected=""

  if detected="$(detect_lan_interface)" && iface_has_ipv4 "${detected}"; then
    export_lan_interface "${detected}"
    LAN_IF="${detected}"
    echo "[entrypoint] LAN/WiFi ready on ${detected}"
    apply_routes true
    return 0
  fi

  if [ "${LAN_IF}" != "auto" ] && [ -n "${LAN_IF}" ] && ! iface_exists "${LAN_IF}"; then
    echo "[entrypoint] WARN: ${LAN_IF} not found — auto-detecting:"
    log_ipv4_interfaces "[entrypoint]   "
    LAN_IF="auto"
    export LAN_INTERFACE="auto"
  fi

  echo "[entrypoint] waiting for WiFi/LAN IPv4 (timeout=${LAN_WAIT_TIMEOUT_S}s)…"
  while [ "${attempt}" -lt "${LAN_WAIT_TIMEOUT_S}" ]; do
    if detected="$(detect_lan_interface)" && iface_has_ipv4 "${detected}"; then
      export_lan_interface "${detected}"
      LAN_IF="${detected}"
      echo "[entrypoint] LAN/WiFi ready on ${detected}"
      apply_routes true
      return 0
    fi
    if [ $((attempt % 5)) -eq 0 ]; then
      echo "[entrypoint] still waiting — current IPv4 interfaces:"
      log_ipv4_interfaces "[entrypoint]   "
    fi
    attempt=$((attempt + 1))
    sleep 1
  done

  if detected="$(detect_lan_interface)"; then
    export_lan_interface "${detected}"
    LAN_IF="${detected}"
    echo "[entrypoint] WARN: timeout — continuing with ${detected}"
  else
    echo "[entrypoint] WARN: no WiFi/LAN yet — set LAN_INTERFACE in .env (local SSH may be down)"
    ip link show 2>/dev/null | sed 's/^/[entrypoint]   /' || true
  fi
  apply_routes true
}

wait_for_lidar() {
  echo "[entrypoint] waiting for Mid-360 at ${LIDAR_IP} via ${LIDAR_IF} (host=${PC_IP}, timeout=${LIDAR_WAIT_TIMEOUT_S}s, 0=forever)…"
  local start attempt now elapsed had_pc_ip=false
  start=$(date +%s)
  attempt=0
  while true; do
    refresh_ifaces
    apply_routes true

    if iface_has_pc_ip "${LIDAR_IF}" "${PC_IP}"; then
      if [ "${had_pc_ip}" = "false" ] && [ "${LINK_SETTLE_S}" -gt 0 ]; then
        echo "[entrypoint] ${LIDAR_IF} has ${PC_IP} — link settle (${LINK_SETTLE_S}s)…"
        sleep "${LINK_SETTLE_S}"
        apply_routes true
      fi
      had_pc_ip=true
    fi

    if lidar_ready; then
      if [ "${attempt}" -le 1 ]; then
        CONCURRENT_BOOT=1
      fi
      if [ "${CONCURRENT_BOOT}" -eq 1 ]; then
        echo "[entrypoint] concurrent boot — Mid-360 was already up"
      fi
      echo "[entrypoint] Mid-360 ready: ${LIDAR_IP} via ${LIDAR_IF} with ${PC_IP} (attempt $((attempt + 1)))"
      apply_routes true
      local warmup="${LIDAR_UDP_WARMUP_S}"
      if [ "${CONCURRENT_BOOT}" -eq 1 ]; then
        warmup="${LIDAR_CONCURRENT_WARMUP_S}"
      fi
      if [ "${warmup}" -gt 0 ]; then
        echo "[entrypoint] Mid-360 UDP warm-up (${warmup}s)…"
        sleep "${warmup}"
      fi
      return 0
    fi

    attempt=$((attempt + 1))
    if [ $((attempt % 5)) -eq 1 ]; then
      log_lidar_route_status
      echo "[entrypoint] still waiting for Mid-360 — check ethernet cable / lidar IP (SN last two digits → 192.168.1.1XX)"
    fi
    if [ "${LIDAR_WAIT_TIMEOUT_S}" -gt 0 ]; then
      now=$(date +%s)
      elapsed=$((now - start))
      if [ "${elapsed}" -ge "${LIDAR_WAIT_TIMEOUT_S}" ]; then
        log_lidar_route_status
        echo "[entrypoint] timed out waiting for Mid-360"
        return 1
      fi
    fi
    sleep 2
  done
}

wait_for_roscore() {
  echo "[entrypoint] waiting for roscore…"
  local attempt
  for attempt in $(seq 1 60); do
    if rostopic list >/dev/null 2>&1; then
      echo "[entrypoint] roscore is up (attempt ${attempt})"
      return 0
    fi
    if ! launch_alive; then
      echo "[entrypoint] roslaunch died before roscore came up"
      return 1
    fi
    sleep 1
  done
  echo "[entrypoint] timed out waiting for roscore"
  return 1
}

wait_for_topic() {
  local topic="$1"
  local label="$2"
  echo "[entrypoint] waiting for ${label} (${topic})…"
  local attempt=0
  while [ "${attempt}" -lt "${TOPIC_WAIT_TIMEOUT_S}" ]; do
    if timeout 5 rostopic echo -n 1 "${topic}" --noarr >/dev/null 2>&1; then
      echo "[entrypoint] ${label} flowing"
      return 0
    fi
    if ! launch_alive; then
      echo "[entrypoint] roslaunch died while waiting for ${label}"
      return 1
    fi
    attempt=$((attempt + 1))
    sleep 1
  done
  echo "[entrypoint] timed out waiting for ${label}"
  return 1
}

restart_lidar_stack() {
  if ! rostopic list >/dev/null 2>&1; then
    return 0
  fi
  echo "[entrypoint] restarting Mid-360 driver + Point-LIO for clean init…"
  apply_routes true
  if ! lidar_ready; then
    echo "[entrypoint] Mid-360 route lost before restart — re-waiting…"
    wait_for_lidar_route || true
  fi
  rosnode kill "${LIO_NODE}" >/dev/null 2>&1 || true
  rosnode kill "${DRIVER_NODE}" >/dev/null 2>&1 || true
  sleep 3
  apply_routes true
  wait_for_topic "${IMU_TOPIC}" "IMU" || return 1
  wait_for_topic "${CLOUD_TOPIC}" "cloud" || return 1
}

stamp_livox_config() {
  local src="${CONFIG_DIR}/MID360_config.json"
  echo "[entrypoint] applying Mid-360 config:"
  echo "  lidar_ip = ${LIDAR_IP}"
  echo "  host_ip  = ${PC_IP}"
  echo "  output   = ${LIVOX_CONFIG_PATH}"
  if [ ! -f "${src}" ]; then
    echo "[entrypoint] WARN: ${src} missing — driver will use image defaults"
    return 0
  fi
  python3 "${SCRIPTS_DIR}/stamp-livox-config.py" "${src}" "${LIVOX_CONFIG_PATH}" \
    || echo "[entrypoint] WARN: stamp-livox-config failed"
}

relay_alive() {
  [ -n "${RELAY_PID}" ] && kill -0 "${RELAY_PID}" 2>/dev/null
}

start_relay() {
  relay_alive && return 0
  local MYVIEW_HOST="" MYVIEW_PORT="" MYVIEW_ENABLED="" MYVIEW_SERVER_URL="" MYVIEW_PUSH="" LIDAR_IP=""
  eval "$(python3 "${SCRIPTS_DIR}/myview_settings.py" shell 2>/dev/null || true)"
  # Each uplink's server: "wifi>ws://192.168.1.100:3000 4g>ws://1.2.3.4:3000".
  echo "[relay-sup] starting relay → MyView ${MYVIEW_PUSH:-${MYVIEW_SERVER_URL}}"
  (cd "${RELAY_DIR}" && exec taskset -c "${AUX_CPUS}" python3 relay.py) &
  RELAY_PID=$!
}

stop_relay() {
  if relay_alive; then
    kill -TERM "${RELAY_PID}" 2>/dev/null || true
    local _
    for _ in 1 2 3 4 5; do
      relay_alive || break
      sleep 1
    done
    kill -KILL "${RELAY_PID}" 2>/dev/null || true
    wait "${RELAY_PID}" 2>/dev/null || true
  fi
  RELAY_PID=""
}

# The settings page writes myview.json and fix-routes writes route.json
# (myview_settings.py signature: enabled|settings|via|iface@address of each
# uplink pushed by). New settings mean a new relay; the hotspot's name and
# password are not among them, the host's wifi_hotspot.py joins it and what
# comes of that shows here as an uplink that moved. A moved uplink only means
# connecting anew: a socket opened on the old uplink, or from the address the
# WiFi had on another hotspot, keeps its old source address after the route
# moves. The relay is told (USR1) and does that itself, for the sender whose
# uplink it was (of two, in 两路同时推送), keeping what it has to send:
# restarted, what Point-LIO made while there was no relay was never sent, and
# walking out of the WiFi's reach and back left the path on MyView with
# pieces missing (4, 6 and 11 s of it in one walk).
relay_supervisor() {
  trap 'stop_relay; exit 0' TERM INT
  local sig="" new enabled conf="" new_conf
  echo "[relay-sup] watching MyView settings (every ${RELAY_SUPERVISOR_INTERVAL_S}s)"
  while true; do
    new="$(python3 "${SCRIPTS_DIR}/myview_settings.py" signature 2>/dev/null || echo "0|error")"
    enabled="${new%%|*}"
    new_conf="${new%|*|*}"
    if [ "${new}" != "${sig}" ]; then
      if [ -n "${sig}" ] && [ "${new_conf}" = "${conf}" ] && [ "${enabled}" = "1" ] && relay_alive; then
        echo "[relay-sup] uplink changed (${new#"${new_conf}"|}) — relay connects anew"
        kill -USR1 "${RELAY_PID}" 2>/dev/null || true
      else
        if [ -n "${sig}" ] && relay_alive; then
          echo "[relay-sup] MyView settings changed — restarting relay"
        fi
        stop_relay
        if [ "${enabled}" != "1" ] && [ -n "${sig}" ]; then
          echo "[relay-sup] MyView push disabled"
        fi
      fi
      sig="${new}"
      conf="${new_conf}"
    fi
    if [ "${enabled}" = "1" ] && ! relay_alive; then
      if [ -n "${RELAY_PID}" ]; then
        echo "[relay-sup] relay exited — restarting"
      fi
      start_relay
    fi
    sleep "${RELAY_SUPERVISOR_INTERVAL_S}" || true
  done
}

start_relay_supervisor() {
  if [ -n "${RELAY_SUP_PID}" ] && kill -0 "${RELAY_SUP_PID}" 2>/dev/null; then
    return 0
  fi
  relay_supervisor &
  RELAY_SUP_PID=$!
}

start_local_viewer() {
  if [ "${LOCAL_VIEWER}" != "true" ]; then
    return 0
  fi
  if [ -n "${VIEWER_PID}" ] && kill -0 "${VIEWER_PID}" 2>/dev/null; then
    return 0
  fi
  echo "[entrypoint] starting on-board viewer http://0.0.0.0:${LOCAL_VIEWER_PORT:-8080}/"
  cd "${VIEWER_DIR}"
  taskset -c "${AUX_CPUS}" python3 server.py &
  VIEWER_PID=$!
}

# The viewer and relay only see what map_frame.py publishes, so keep it up.
map_frame_supervisor() {
  local pid=""
  trap '[ -n "${pid}" ] && kill -TERM "${pid}" 2>/dev/null; exit 0' TERM INT
  while true; do
    # -u: a ride should show in `docker logs` when it happens, not 8 KB later.
    taskset -c "${AUX_CPUS}" python3 -u "${SCRIPTS_DIR}/map_frame.py" &
    pid=$!
    wait "${pid}" || true
    echo "[entrypoint] map_frame exited — restarting"
    sleep 2
  done
}

# The walls of the map as straight pieces, for the viewer and MyView to draw
# as slabs (scripts/wall_map.py). Nothing else waits for it.
wall_map_supervisor() {
  local pid=""
  trap '[ -n "${pid}" ] && kill -TERM "${pid}" 2>/dev/null; exit 0' TERM INT
  while true; do
    taskset -c "${AUX_CPUS}" python3 -u "${SCRIPTS_DIR}/wall_map.py" &
    pid=$!
    wait "${pid}" || true
    echo "[entrypoint] wall_map exited — restarting"
    sleep 5
  done
}

# Point-LIO has no IMU but what lio_imu.py passes on, so keep it up.
lio_imu_supervisor() {
  local pid=""
  trap '[ -n "${pid}" ] && kill -TERM "${pid}" 2>/dev/null; exit 0' TERM INT
  while true; do
    taskset -c "${AUX_CPUS}" python3 -u "${SCRIPTS_DIR}/lio_imu.py" &
    pid=$!
    wait "${pid}" || true
    echo "[entrypoint] lio_imu exited — restarting"
    sleep 1
  done
}

# Raw lidar + IMU of a walk, to run it through Point-LIO again with other
# settings (scripts/replay-walk.sh). About 175 MB a minute: for tuning, not
# for leaving on. Recorded while the settings page's box is ticked
# (record_wanted): looked at every few seconds, rosbag started and stopped.
record_supervisor() {
  trap 'stop_bag_recorder; exit 0' TERM INT
  while true; do
    if record_wanted; then
      if [ -z "${BAG_PID}" ] || ! kill -0 "${BAG_PID}" 2>/dev/null; then
        start_bag_recorder
      fi
    elif [ -n "${BAG_PID}" ]; then
      echo "[entrypoint] test data: recording stopped"
      stop_bag_recorder
    fi
    sleep 3 &
    wait $! || true
  done
}

# rosbag closes the bag it is writing on INT.
stop_bag_recorder() {
  [ -n "${BAG_PID}" ] || return 0
  local _
  kill -INT "${BAG_PID}" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    kill -0 "${BAG_PID}" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL "${BAG_PID}" 2>/dev/null || true
  wait "${BAG_PID}" 2>/dev/null || true
  BAG_PID=""
}

start_bag_recorder() {
  mkdir -p "${LIDAR_BAG_DIR}" || return 0
  local minutes="${LIDAR_BAG_MINUTES:-30}" oldest
  # Delete the oldest until what is kept leaves room for this run. keep/ is
  # where walks are put aside by hand: counted, it was over the limit by
  # itself, and every start deleted the whole of the walk before.
  local keep_kb=$(( (${LIDAR_BAG_MAX_MB:-8000} - minutes * 180) * 1024 ))
  while [ "$(du -sk --exclude=keep "${LIDAR_BAG_DIR}" | cut -f1)" -gt "${keep_kb}" ]; do
    oldest="$(ls -tr "${LIDAR_BAG_DIR}"/*.bag* 2>/dev/null | head -1 || true)"
    [ -n "${oldest}" ] || break
    rm -f "${oldest}"
  done
  echo "[entrypoint] recording raw lidar + IMU to ${LIDAR_BAG_DIR} (last ${minutes} min)"
  local before=/tmp/lidar-bags-before
  ls "${LIDAR_BAG_DIR}"/walk_*.bag > "${before}" 2>/dev/null || true
  taskset -c "${AUX_CPUS}" rosbag record --lz4 --split --duration=60 -o "${LIDAR_BAG_DIR}/walk" \
    "${IMU_TOPIC}" "${CLOUD_TOPIC}" "${LIO_ODOM_OUT:-${ODOM_TOPIC}}" __name:=lidar_bag >/dev/null 2>&1 &
  BAG_PID=$!
  # rosbag splits by the wall clock. The board boots with a stale one, and
  # when NTP first answers it goes forward by minutes: rosbag then closes an
  # empty split for every minute that never was, and --max-splits deleted as
  # many real ones for them (the first minute of a walk, in the field). So
  # the last ${minutes} are kept here instead, counting only bags with
  # something in them.
  ( trap - TERM INT
    while kill -0 "${BAG_PID}" 2>/dev/null; do
      sleep 20
      prune_bags "${minutes}" "${before}"
    done ) &
}

# Of the bags this run has closed: delete the empty ones, and all but the
# newest $1 of the rest. $2 lists the bags that were there before this run.
prune_bags() {
  local f kept=0
  for f in $(ls "${LIDAR_BAG_DIR}"/walk_*.bag 2>/dev/null | grep -vxFf "$2" \
             | sed 's/.*_\([0-9]*\)\.bag$/\1 &/' | sort -rn | cut -d' ' -f2-); do
    if [ "$(stat -c %s "${f}" 2>/dev/null || echo 0)" -lt 65536 ]; then
      rm -f "${f}"
      continue
    fi
    kept=$((kept + 1))
    [ "${kept}" -le "$1" ] || rm -f "${f}"
  done
}

# Point-LIO is respawned by roslaunch. Kill it before its RSS can fill the
# board: the host OOM path freezes SSH and the viewer while ping still works.
pointlio_mem_guard() {
  local max_mb="${POINTLIO_RSS_MAX_MB:-2560}"
  local max_kb=$((max_mb * 1024))
  echo "[entrypoint] pointlio memory guard: restart above ${max_mb} MB"
  while true; do
    local pid rss
    pid="$(pgrep -n -f /pointlio_mapping || true)"
    if [ -n "${pid}" ] && [ -r "/proc/${pid}/status" ]; then
      echo 1000 > "/proc/${pid}/oom_score_adj" 2>/dev/null || true
      rss="$(awk '/^VmRSS:/ {print $2}' "/proc/${pid}/status")"
      if [ "${rss:-0}" -gt "${max_kb}" ]; then
        echo "[entrypoint] pointlio rss ${rss} kB > ${max_kb} kB — restarting it so SSH and the viewer stay up"
        kill -9 "${pid}" 2>/dev/null || true
      fi
    fi
    sleep 5
  done
}

# Images built before patch-livox-driver.py existed stamp with the wall clock;
# the T6 steps that clock at boot (no RTC battery) and Point-LIO diverges.
ensure_driver_patched() {
  local src="${CATKIN_WS:-/opt/catkin_ws}/src/livox_ros_driver2"
  [ -d "${src}" ] || return 0
  grep -q MONOTONIC_STAMPS "${src}/src/comm/pub_handler.cpp" && return 0
  echo "[entrypoint] patching livox_ros_driver2 for monotonic timestamps…"
  python3 "${SCRIPTS_DIR}/patch-livox-driver.py" "${src}" \
    && (cd "${CATKIN_WS:-/opt/catkin_ws}" && catkin build --no-deps livox_ros_driver2 >/dev/null 2>&1) \
    || echo "[entrypoint] WARN: livox driver patch/build failed — stamps follow the wall clock"
}

# Point-LIO is patched when the image is built (scripts/patch-point-lio.py).
# Code pulled onto a board whose image is older runs the unpatched one, and
# nothing else says so.
warn_if_image_is_old() {
  local src="${CATKIN_WS:-/opt/catkin_ws}/src/point_lio"
  [ -d "${src}/src" ] || return 0
  if ! grep -q "buffers(mtx_buffer)" "${src}/src/li_initialization.cpp" 2>/dev/null \
     || ! grep -rq "carried_acc" "${src}/src" "${src}/include" 2>/dev/null; then
    echo "[entrypoint] WARN: the Point-LIO in this image is older than scripts/patch-point-lio.py —" \
      "rebuild it: docker compose build && docker compose up -d"
  fi
  return 0
}

signal_recalibrate() {
  if rostopic list >/dev/null 2>&1; then
    rostopic pub -1 /myview_relay/recalibrate std_msgs/Bool "data: true" >/dev/null 2>&1 || true
  fi
}

# map_frame.py ties a restarted Point-LIO to the map there was. Only when it
# is acting on what it sees (ELEVATOR_GUARD=true; watch only looks on).
map_kept_on_restart() {
  [ "${ELEVATOR_GUARD}" = "true" ] && [ "${MAP_KEEP_ON_RESTART}" != "false" ]
}

network_watchdog() {
  local lidar_up=1 down_count=0 up_count=0
  echo "[watchdog] monitoring Mid-360 + routes every ${LIDAR_WATCHDOG_INTERVAL_S}s"
  while true; do
    refresh_ifaces
    apply_routes true

    if ! myview_route_ok; then
      log_myview_route_status
      apply_routes true
    fi

    if ping_lidar && lidar_route_ok "${LIDAR_IP}" "${LIDAR_IF}"; then
      down_count=0
      up_count=$((up_count + 1))
      if [ "${lidar_up}" -eq 0 ] && [ "${up_count}" -ge "${LIDAR_UP_THRESHOLD}" ]; then
        echo "[watchdog] Mid-360 stable again — full stack re-init"
        apply_routes true
        sleep "${LIDAR_UDP_WARMUP_S}"
        restart_lidar_stack || true
        sleep "${IMU_SETTLE_S}"
        restart_lidar_stack || true
        wait_for_topic "${ODOM_TOPIC}" "odometry" || true
        if map_kept_on_restart; then
          echo "[watchdog] Mid-360 back — map_frame carries the map on, no new map session"
        else
          signal_recalibrate
        fi
        lidar_up=1
      elif [ "${lidar_up}" -eq 1 ]; then
        up_count=0
      fi
    else
      up_count=0
      down_count=$((down_count + 1))
      if [ "${lidar_up}" -eq 1 ] && [ "${down_count}" -ge "${LIDAR_DOWN_THRESHOLD}" ]; then
        echo "[watchdog] Mid-360 unreachable on ${LIDAR_IF} (${down_count} consecutive checks)"
        lidar_up=0
      fi
    fi
    sleep "${LIDAR_WATCHDOG_INTERVAL_S}"
  done
}

cleanup() {
  echo "[entrypoint] shutting down (caught signal)"
  if [ -n "${WATCHDOG_PID}" ] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill -TERM "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  if [ -n "${MEM_GUARD_PID}" ] && kill -0 "${MEM_GUARD_PID}" 2>/dev/null; then
    kill -TERM "${MEM_GUARD_PID}" 2>/dev/null || true
  fi
  if [ -n "${LIO_GUARD_PID}" ] && kill -0 "${LIO_GUARD_PID}" 2>/dev/null; then
    kill -TERM "${LIO_GUARD_PID}" 2>/dev/null || true
  fi
  if [ -n "${MAP_FRAME_PID}" ] && kill -0 "${MAP_FRAME_PID}" 2>/dev/null; then
    kill -TERM "${MAP_FRAME_PID}" 2>/dev/null || true
  fi
  if [ -n "${LIO_IMU_PID}" ] && kill -0 "${LIO_IMU_PID}" 2>/dev/null; then
    kill -TERM "${LIO_IMU_PID}" 2>/dev/null || true
  fi
  if [ -n "${WALL_MAP_PID}" ] && kill -0 "${WALL_MAP_PID}" 2>/dev/null; then
    kill -TERM "${WALL_MAP_PID}" 2>/dev/null || true
  fi
  if [ -n "${RECORD_SUP_PID}" ] && kill -0 "${RECORD_SUP_PID}" 2>/dev/null; then
    kill -TERM "${RECORD_SUP_PID}" 2>/dev/null || true      # it closes rosbag's bag
  fi
  if [ -n "${LINK_MON_PID}" ] && kill -0 "${LINK_MON_PID}" 2>/dev/null; then
    kill -TERM "${LINK_MON_PID}" 2>/dev/null || true
  fi
  if [ -n "${ROUTE_GUARD_PID}" ] && kill -0 "${ROUTE_GUARD_PID}" 2>/dev/null; then
    kill -TERM "${ROUTE_GUARD_PID}" 2>/dev/null || true
  fi
  if [ -n "${RELAY_SUP_PID}" ] && kill -0 "${RELAY_SUP_PID}" 2>/dev/null; then
    kill -TERM "${RELAY_SUP_PID}" 2>/dev/null || true
  fi
  # The supervisor stops its relay on TERM; this catches a relay it left behind.
  pkill -TERM -f "python3 relay.py" 2>/dev/null || true
  if [ -n "${VIEWER_PID}" ] && kill -0 "${VIEWER_PID}" 2>/dev/null; then
    kill -TERM "${VIEWER_PID}" 2>/dev/null || true
  fi
  if launch_alive; then
    kill -TERM "${LAUNCH_PID}" 2>/dev/null || true
    local _
    for _ in 1 2 3 4 5; do
      launch_alive || break
      sleep 1
    done
    kill -KILL "${LAUNCH_PID}" 2>/dev/null || true
  fi
  exit 0
}
trap cleanup TERM INT

# ── 1. WiFi + routes (4G is picked up whenever it appears) ──────────
wait_for_lan
start_link_monitor
start_boot_route_guard

# ── 2. Stamp Mid-360 JSON ───────────────────────────────────────────
stamp_livox_config

# ── 3. Early roscore + local viewer (+ MyView relay supervisor) ─────
start_roscore || cleanup
start_local_viewer
if [ "${RELAY_START_EARLY}" = "true" ]; then
  start_relay_supervisor
fi

# ── 4. Mid-360 ready ────────────────────────────────────────────────
wait_for_lidar

# ── 5. Re-verify route, then start roslaunch ────────────────────────
wait_for_lidar_route
apply_routes true
ensure_driver_patched
warn_if_image_is_old
echo "[entrypoint] starting roslaunch ${LAUNCH_FILE}"
roslaunch --screen "${LAUNCH_FILE}" &
LAUNCH_PID=$!

wait_for_roscore || cleanup
if [ "${LIO_SEED_GRAVITY}" = "true" ]; then
  lio_imu_supervisor &
  LIO_IMU_PID=$!
fi
python3 "${SCRIPTS_DIR}/lio_watchdog.py" &
LIO_GUARD_PID=$!
if [ "${ELEVATOR_GUARD}" != "false" ]; then
  map_frame_supervisor &
  MAP_FRAME_PID=$!
fi
if [ "${WALL_MAP:-true}" = "true" ]; then
  wall_map_supervisor &
  WALL_MAP_PID=$!
fi

# ── 6. First sensor window + settle ─────────────────────────────────
wait_for_topic "${IMU_TOPIC}" "IMU" || cleanup
wait_for_topic "${CLOUD_TOPIC}" "cloud" || cleanup

if [ "${CONCURRENT_BOOT}" -eq 1 ]; then
  echo "[entrypoint] concurrent boot — discarding stale first lidar session…"
  restart_lidar_stack || cleanup
  echo "[entrypoint] post-discard IMU settle (${IMU_SETTLE_S}s — keep device still)…"
  sleep "${IMU_SETTLE_S}"
else
  echo "[entrypoint] IMU settle (${IMU_SETTLE_S}s — keep device still)…"
  sleep "${IMU_SETTLE_S}"
fi

# ── 7. Full stack restart + second settle ───────────────────────────
if [ "${LIO_RESTART_ON_READY}" = "true" ]; then
  restart_lidar_stack || cleanup
  echo "[entrypoint] post-restart IMU settle (${IMU_SETTLE_S}s)…"
  sleep "${IMU_SETTLE_S}"
fi

wait_for_topic "${ODOM_TOPIC}" "odometry" || cleanup
apply_routes true
signal_recalibrate
echo "[entrypoint] pipeline ready — Mid-360 stack calibrated"

# ── 8. Network watchdog ─────────────────────────────────────────────
network_watchdog &
WATCHDOG_PID=$!
pointlio_mem_guard &
MEM_GUARD_PID=$!
record_supervisor &
RECORD_SUP_PID=$!

# ── 9. Keep the on-board viewer as the main process ─────────────────
start_local_viewer
start_relay_supervisor
if [ -n "${VIEWER_PID}" ]; then
  wait "${VIEWER_PID}"
  RC=$?
  echo "[entrypoint] local viewer exited rc=${RC}"
else
  wait "${LAUNCH_PID}"
  RC=$?
fi
cleanup
exit "${RC}"
