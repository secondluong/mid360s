"""Device settings and on-demand test data management over the producer WS."""
import json
import threading

import myview_settings as ms


_lock = threading.Lock()  # WiFi and 4G share the same board and files.
_cloud = ms.CLOUD_FIELDS


def snapshot():
    saved = ms.load()
    return dict({k: saved[k] for k in _cloud}, recordTest=ms.record_on())


def _apply(patch):
    # Never pass arbitrary remote fields to the local settings page's save().
    if not isinstance(patch, dict) or not patch or set(patch) - {*_cloud, "recordTest"}:
        raise ValueError("invalid fields")
    if "recordTest" in patch and type(patch["recordTest"]) is not bool:
        raise ValueError("invalid record flag")
    cloud = {k: patch[k] for k in _cloud if k in patch}
    if cloud:
        if set(cloud) != set(_cloud) or type(cloud["cloudMaxPoints"]) is not int:
            raise ValueError("incomplete cloud settings")
        if any(type(cloud[k]) not in (float, int) for k in ("cloudHz", "cloudVoxel")):
            raise ValueError("invalid number")
        current = ms.load()
        candidate, errors = ms.merge(cloud, current)
        if errors or any(candidate[k] != cloud[k] for k in _cloud):
            raise ValueError("invalid cloud settings")
        if any(current[k] != candidate[k] for k in _cloud):
            _, errors = ms.save(cloud)  # entrypoint supervisor reloads just the relay
            if errors:
                raise ValueError("cannot save cloud settings")
    if "recordTest" in patch and ms.record_on() != patch["recordTest"]:
        ms.set_record(patch["recordTest"])


def _test_data(message, request_id):
    reply = {"type": "testData:result", "requestId": request_id, "ok": False}
    try:
        if message["type"] == "testData:clear":
            if type(message.get("kept")) is not bool:
                return reply
            reply.update(ms.clear_test_data(kept=message["kept"]))
            reply.setdefault("failed", 0)
        reply.update(record=ms.record_view(), ok=True)
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return reply


def handle(message):
    if not isinstance(message, dict) or message.get("type") not in ("settings:set", "testData:get", "testData:clear"):
        return None
    request_id = message.get("requestId")
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 64:
        return None
    with _lock:
        if message["type"] != "settings:set":
            return _test_data(message, request_id)
        try:
            _apply(message.get("settings"))
            ok = True
        except (ValueError, TypeError, OverflowError, OSError):
            ok = False
        return {"type": "settings:ack", "requestId": request_id, "ok": ok,
                "settings": snapshot()}


def listen(ws, active, timeout_error):
    """One reader per connection. Never hold up pose delivery waiting for a command."""
    def send(obj):
        ws.send(json.dumps(obj, separators=(",", ":")))

    last = snapshot()
    send({"type": "settings:report", "settings": last, "testData": True})
    while active():
        try:
            raw = ws.recv()
        except timeout_error:
            # The other uplink may have switched recording; cloud changes restart the relay.
            if active() and ms.record_on() != last["recordTest"]:
                last = snapshot()
                send({"type": "settings:report", "settings": last, "testData": True})
            continue
        if not raw or not active():
            return
        if not isinstance(raw, str) or len(raw) > 2048:
            continue
        try:
            message = json.loads(raw)
        except ValueError:
            continue
        reply = handle(message)
        if reply:
            if reply["type"] == "settings:ack":
                last = reply["settings"]
            send(reply)
