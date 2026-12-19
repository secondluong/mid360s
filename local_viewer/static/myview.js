(() => {
  const $ = (id) => document.getElementById(id);
  const pill = $("mvPill");
  const modal = $("mvModal");
  const form = $("mvForm");
  const elStatus = $("mvStatus");
  const elMsg = $("mvMsg");
  const VIA = { wifi: "WiFi", "4g": "4G", both: "WiFi+4G" };
  const MODE = { auto: "自动切换（优先 WiFi）", wifi: "只走 WiFi", "4g": "只走 4G", both: "WiFi 和 4G 两路同时推送" };
  const MODE_NOTE = {
    auto: "WiFi 连得上它那一路的服务器就走 WiFi，连不上时走 4G 推到公网服务器。",
    wifi: "只经 WiFi 推：推到局域网服务器，没填就推到公网服务器。",
    "4g": "只经 4G 推到公网服务器。",
    both: "WiFi 推局域网服务器、4G 推公网服务器，各推各的，一路断了不影响另一路。两个服务器都要填。",
  };
  const LEGS = ["wifi", "4g"];
  const QUALITY = { smooth: "流畅", standard: "标清", high: "高清", ultra: "超清", custom: "自定义" };
  // Used until the board has said its own (settings.cloudQualities, myview_settings.py).
  const QUALITIES = {
    smooth: { cloudVoxel: 0.4, cloudHz: 2, cloudMaxPoints: 8000 },
    standard: { cloudVoxel: 0.4, cloudHz: 5, cloudMaxPoints: 8000 },
    high: { cloudVoxel: 0.2, cloudHz: 5, cloudMaxPoints: 20000 },
    ultra: { cloudVoxel: 0, cloudHz: 10, cloudMaxPoints: 20000 },
  };
  let last = null;
  let busy = false;
  // Per sender of the relay ("wifi" / "4g", or "" for the one there mostly is):
  // { t, bytes } of the status before the last one, and the cloud bytes a
  // second going to MyView, measured between two polls.
  const sent = {};
  const rate = {};

  function viaText(route) {
    if (!route || !route.via || route.via === "none") return "无";
    const legs = route.legs || {};
    const on = LEGS.filter((leg) => legs[leg] && legs[leg].active);
    if (!on.length) return `${VIA[route.via] || route.via}（${route.iface}）`;
    return on.map((leg) => `${VIA[leg]}（${legs[leg].iface}）`).join(" + ");
  }

  // Each sender of the relay as the status has it: one, or in 两路同时推送 one for each server.
  function senders(relay) {
    if (!relay) return [];
    return Array.isArray(relay.legs) && relay.legs.length ? relay.legs : [relay];
  }

  // ws://1.2.3.4:3000/ws/lidar?role=… -> 1.2.3.4:3000
  function hostPort(url) {
    const m = /^wss?:\/\/([^/?]+)/.exec(url || "");
    return m ? m[1] : url || "";
  }

  function pushes(s) {
    return !!(s && s.enabled && (s.host || s.lanHost));
  }

  function pillState(st) {
    const s = st.settings || {};
    const r = st.route || {};
    const relay = st.relay || {};
    if (!pushes(s)) return ["MyView 未启用", "idle", "点“设置”填写服务器 IP 和端口"];
    const all = senders(relay);
    const up = all.filter((e) => e.connected);
    if (up.length) {
      const names = up.map((e) => VIA[e.leg] || "?").join("+");
      const title = up.map((e) => `${VIA[e.leg] || "推送"} → ${hostPort(e.url)}`).join("，");
      if (up.length < all.length) return [`MyView 只连上 ${names}`, "wait", `${title}；出口 ${viaText(r)}`];
      return [`MyView 已连接 · ${names}`, "on", `${title}；出口 ${viaText(r)}`];
    }
    if (r.via === "none" && r.enabled) {
      return ["MyView 无可用网络", "off", r.reason || "WiFi 和 4G 都不可用"];
    }
    return ["MyView 连接中…", "wait", relay.lastError || r.reason || s.url];
  }

  function qualities() {
    return (last && last.settings && last.settings.cloudQualities) || QUALITIES;
  }

  function qualityText(q) {
    const voxel = Number(q.cloudVoxel);
    const each = voxel > 0 ? `每帧每 ${voxel} 米留一个点` : "每帧的点全发";
    return `${each}，每秒 ${Number(q.cloudHz)} 帧`;
  }

  function fmtRate(bps) {
    const kb = bps / 1000;
    return `约 ${kb < 100 ? kb.toFixed(1) : kb.toFixed(0)} kB/秒（每分钟 ${((bps * 60) / 1e6).toFixed(1)} MB）`;
  }

  // The cloud's share of the uplink, from how many bytes the relay sent
  // between this poll and the one before.
  function measure(relay) {
    const t = relay && relay.t;
    const seen = {};
    senders(relay).forEach((e) => {
      const key = e.leg || "";
      const bytes = e.cloudBytesSent;
      if (!e.connected || typeof bytes !== "number" || !t) return;
      seen[key] = true;
      const was = sent[key];
      if (was && t > was.t && bytes >= was.bytes) {
        const now = (bytes - was.bytes) / (t - was.t);
        rate[key] = rate[key] == null ? now : rate[key] * 0.6 + now * 0.4;
      } else if (was && bytes < was.bytes) {
        delete rate[key]; // the relay started again
      }
      if (!was || t > was.t || bytes < was.bytes) sent[key] = { t, bytes };
    });
    Object.keys(sent).forEach((key) => {
      if (!seen[key]) {
        delete sent[key];
        delete rate[key];
      }
    });
  }

  function fmtAgo(t) {
    if (!t) return "—";
    const s = Math.max(0, Date.now() / 1000 - t);
    if (s < 60) return `${s.toFixed(0)} 秒前`;
    if (s < 3600) return `${(s / 60).toFixed(0)} 分钟前`;
    return `${(s / 3600).toFixed(1)} 小时前`;
  }

  function linkLine(name, link, kind) {
    if (!link) return `${name}：未接入`;
    let txt = `${name}：${link.iface} ${link.addr}`;
    if (kind === "wifi" && link.reachable != null) {
      txt += link.reachable ? "，可连到服务器" : `，连不上服务器（${link.error || "失败"}）`;
    }
    if (kind === "wan" && link.internet != null) {
      txt += link.internet ? "，可以上公网" : "，上不了公网";
    }
    return txt;
  }

  // The hotspot of the WiFi scheme, as the host's helper has it.
  function hotspotLine(w) {
    if (!w) return "";
    if (!w.helper) {
      return w.ssid
        ? `热点：主机上连热点的服务（lidar-wifi.service）没有在运行，不会去连 ${w.ssid}`
        : "";
    }
    return `热点：${w.message || "—"}`;
  }

  function senderLine(e, many) {
    const name = `${VIA[e.leg] || "推送"} → ${hostPort(e.url)}`;
    if (e.connected) {
      let txt =
        `${name}：已连接，已发点云 ${e.cloudFramesSent || 0} 帧、轨迹点 ${e.posesSent || 0} 个，` +
        `最近点云 ${fmtAgo(e.lastCloudAt)}`;
      const r = rate[e.leg || ""];
      if (many && r != null) txt += `，点云流量${fmtRate(r)}`;
      return txt;
    }
    return `${name}：未连接${e.lastError ? `（${e.lastError}）` : ""}`;
  }

  function renderStatus(st) {
    const s = st.settings || {};
    const r = st.route || {};
    const relay = st.relay || {};
    const lines = [];
    if (!pushes(s)) {
      lines.push("推送未启用。");
    } else {
      lines.push(`推送路由：${MODE[s.via || "auto"]}`);
      lines.push(`当前出口：${viaText(r)}${r.reason ? ` · ${r.reason}` : ""}`);
      const all = senders(relay);
      if (relay.running) {
        all.forEach((e) => lines.push(senderLine(e, all.length > 1)));
      } else {
        lines.push("推送：推送程序启动中…");
      }
      if (relay.connected) {
        let cloud = `点云清晰度：${QUALITY[s.cloudQuality] || "自定义"}（${qualityText(s)}）`;
        if (relay.cloudPoints != null) cloud += `，现在每帧 ${relay.cloudPoints} 点`;
        const one = all.length === 1 ? rate[all[0].leg || ""] : null;
        if (one != null) cloud += `，点云流量${fmtRate(one)}`;
        lines.push(cloud);
      }
    }
    const hotspot = hotspotLine(st.wifi);
    if (hotspot) lines.push(hotspot);
    lines.push(linkLine("WiFi", r.wifi, "wifi"));
    lines.push(linkLine("4G", r.wan, "wan"));
    elStatus.textContent = lines.join("\n");
  }

  function apply(st) {
    last = st;
    measure(st.relay);
    const [text, cls, title] = pillState(st);
    pill.textContent = text;
    pill.className = `pill ${cls}`;
    pill.title = title || "";
    if (!modal.hidden) {
      renderStatus(st);
      renderLidar(st.lidar);
      renderRecord(st.record);
    }
  }

  // ── test data: the 测试数据记录 box and 清除测试数据 ──

  let recBusy = false;

  function fmtBytes(b) {
    if (!(b > 0)) return "0";
    return b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`;
  }

  function renderRecord(r) {
    if (!r) return;
    if (!recBusy) $("recOn").checked = !!r.on;
    $("recMinutes").textContent = r.minutes || 30;
    const state = r.on
      ? r.recording
        ? "正在记录"
        : "已勾选，等采集程序就绪后开始记录"
      : r.recording
      ? "正在停止…"
      : "没有在记录";
    const lines = [`${state} · 已记录 ${fmtBytes(r.bytes)}（${r.files || 0} 个文件）`];
    let disk = r.freeBytes != null ? `磁盘剩余 ${fmtBytes(r.freeBytes)}` : "";
    if (r.keptFiles) disk = `留存的分析数据 ${fmtBytes(r.keptBytes)}（${r.keptFiles} 个文件）${disk ? " · " + disk : ""}`;
    if (disk) lines.push(disk);
    $("recStatus").textContent = lines.join("\n");
    $("recClear").disabled = recBusy || !(r.files || ($("recKept").checked && r.keptFiles));
  }

  function setRecMsg(text, kind) {
    $("recMsg").textContent = text || "";
    $("recMsg").className = `mv-msg ${kind || ""}`;
  }

  async function recPost(url, body, failed) {
    recBusy = true;
    $("recClear").disabled = true;
    try {
      const { ok, data } = await post(url, body);
      if (!ok) {
        setRecMsg(data.error || failed, "bad");
        return null;
      }
      if (last) last.record = data.record;
      return data;
    } catch (e) {
      setRecMsg(`${failed}：${e}`, "bad");
      return null;
    } finally {
      recBusy = false;
      renderRecord(last && last.record);
    }
  }

  async function toggleRecord() {
    const on = $("recOn").checked;
    setRecMsg("");
    const data = await recPost("/api/record", { on }, "没有改成");
    if (data) setRecMsg(on ? "已开始记录测试数据，几秒内生效。" : "已停止记录测试数据。", "good");
  }

  async function clearRecord() {
    const r = (last && last.record) || {};
    const kept = $("recKept").checked;
    let ask = `要删除已记录的测试数据（${fmtBytes(r.bytes)}，${r.files || 0} 个文件）吗？删了找不回来。`;
    if (kept) ask += `\n留存的分析数据（${fmtBytes(r.keptBytes)}，${r.keptFiles || 0} 个文件）也会一起删。`;
    if (r.on) ask += "\n现在正在记录：正在写的那一分钟留着，记录不会停。";
    if (!window.confirm(ask)) return;
    setRecMsg("正在清除…");
    const data = await recPost("/api/record/clear", { kept }, "清除失败");
    if (!data) return;
    $("recKept").checked = false;
    renderRecord(data.record);
    setRecMsg(
      `已清除 ${data.removed} 个文件，腾出 ${fmtBytes(data.freedBytes)}。` + (data.busy ? `正在写的 ${data.busy} 个文件留着。` : ""),
      "good"
    );
  }

  async function refresh() {
    try {
      const res = await fetch("/api/myview", { cache: "no-store" });
      if (res.ok) apply(await res.json());
    } catch (_) {
      // The board may be restarting; the next poll will catch up.
    }
  }

  function renderLidar(l) {
    if (!l) return;
    let txt = ` 当前运行：${l.runningIp || "—"}，${l.odomReady ? "里程计已就绪" : "等待雷达数据"}。`;
    if (l.runningIp && l.lidarIp !== l.runningIp) txt += ` 已保存 ${l.lidarIp}，重启后生效。`;
    $("lidarState").textContent = txt;
  }

  function fillLidar(l) {
    if (!l) return;
    $("lidarIp").value = l.lidarIp || "";
    $("lidarSn").value = "";
    renderLidar(l);
  }

  function lidarPrefix() {
    const l = (last && last.lidar) || {};
    const ip = l.pcIp || l.lidarIp || "192.168.1.50";
    return ip.split(".").slice(0, 3).join(".");
  }

  function showVia() {
    $("mvViaNote").textContent = MODE_NOTE[$("mvVia").value] || "";
  }

  function fillForm(s) {
    $("mvEnabled").checked = !!s.enabled;
    $("mvHost").value = s.host || "";
    $("mvPort").value = s.port || 3000;
    $("mvVia").value = s.via || "auto";
    showVia();
    $("mvSsid").value = s.wifiSsid || "";
    // The password is not sent back to the page: none typed, the one there is stays.
    $("mvPsk").value = "";
    $("mvPsk").placeholder = s.hasWifiPsk ? "已保存，不改就留空" : "热点没有密码就留空";
    $("mvPskShow").checked = false;
    $("mvPsk").type = "password";
    $("mvLanHost").value = s.lanHost || "";
    $("mvLanPort").value = s.lanPort || 3000;
    $("mvToken").value = s.token || "";
    $("mvTokenState").textContent = s.hasToken ? "" : " 当前未设置 Token。";
    $("mvSecure").checked = !!s.secure;
    $("mvDevice").value = s.deviceId || "";
    $("mvHz").value = s.cloudHz != null ? s.cloudHz : 5;
    $("mvPts").value = s.cloudMaxPoints != null ? s.cloudMaxPoints : 8000;
    $("mvVoxel").value = s.cloudVoxel != null ? s.cloudVoxel : 0.4;
    $("mvQuality").value = QUALITY[s.cloudQuality] ? s.cloudQuality : "custom";
    showQuality();
  }

  // A named quality is its three numbers: they are shown, and typed only for "custom".
  function showQuality() {
    const name = $("mvQuality").value;
    const q = qualities()[name];
    if (q) {
      $("mvHz").value = q.cloudHz;
      $("mvPts").value = q.cloudMaxPoints;
      $("mvVoxel").value = q.cloudVoxel;
    }
    ["mvHz", "mvPts", "mvVoxel"].forEach((id) => ($(id).disabled = !!q));
    $("mvQualityNote").textContent = q
      ? `${qualityText(q)}。越清晰 MyView 上的点云越密、出得越快，流量也越大；连上后下面会写出实际流量。`
      : "按“高级”里的点云频率、每帧最大点数和抽稀格子发。";
  }

  function formBody() {
    return {
      enabled: $("mvEnabled").checked,
      host: $("mvHost").value.trim(),
      port: $("mvPort").value.trim(),
      via: $("mvVia").value,
      wifiSsid: $("mvSsid").value.trim(),
      wifiPsk: $("mvPsk").value,
      lanHost: $("mvLanHost").value.trim(),
      lanPort: $("mvLanPort").value.trim(),
      token: $("mvToken").value.trim(),
      clearToken: !$("mvToken").value.trim(),
      secure: $("mvSecure").checked,
      deviceId: $("mvDevice").value.trim(),
      cloudQuality: $("mvQuality").value,
      cloudHz: $("mvHz").value,
      cloudMaxPoints: $("mvPts").value,
      cloudVoxel: $("mvVoxel").value,
    };
  }

  function showErrors(errors) {
    form.querySelectorAll(".mv-err").forEach((el) => {
      el.textContent = (errors && errors[el.dataset.for]) || "";
    });
    if (errors && (errors.deviceId || errors.cloudHz || errors.cloudMaxPoints || errors.cloudVoxel)) {
      $("mvAdv").open = true;
    }
  }

  function setMsg(text, kind) {
    elMsg.textContent = text || "";
    elMsg.className = `mv-msg ${kind || ""}`;
  }

  function setBusy(on) {
    busy = on;
    ["mvTest", "mvSave"].forEach((id) => ($(id).disabled = on));
  }

  function open() {
    showErrors(null);
    setMsg("");
    setRecMsg("");
    $("recKept").checked = false;
    if (last) {
      fillForm(last.settings || {});
      fillLidar(last.lidar);
      renderStatus(last);
      renderRecord(last.record);
    }
    modal.hidden = false;
  }

  function close() {
    if (busy) return;
    modal.hidden = true;
  }

  async function post(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let data = {};
    try {
      data = await res.json();
    } catch (_) {}
    return { ok: res.ok && data.ok !== false, data };
  }

  function testLine(name, r) {
    if (!r) return `${name}：未接入`;
    if (r.ok == null) return `${name}（${r.iface}）：这一路没有填服务器`;
    const to = `${name}（${r.iface}）→ ${r.host}:${r.port}`;
    if (r.ok) return `${to}：能连上，${r.ms} ms`;
    let t = `${to}：连不上（${r.error || "失败"}）`;
    if (r.internet === false) t += "，4G 上不了公网";
    return t;
  }

  async function testConn() {
    showErrors(null);
    const body = formBody();
    if (!body.host && !body.lanHost) {
      showErrors({ host: "先填服务器 IP" });
      return;
    }
    setBusy(true);
    setMsg("正在测试 …");
    try {
      const { ok, data } = await post("/api/myview/test", body);
      if (!ok) {
        showErrors(data.errors);
        setMsg(data.error || "测试失败", "bad");
        return;
      }
      if (data.error) {
        setMsg(data.error, "bad");
        return;
      }
      const wifiOk = !!(data.wifi && data.wifi.ok);
      const wanOk = !!(data.wan && data.wan.ok);
      let choice;
      let good;
      if (body.via === "both") {
        good = wifiOk && wanOk;
        choice = good ? "两路都能推。" : wifiOk ? "只有 WiFi 这一路能推。" : wanOk ? "只有 4G 这一路能推。" : "两路都连不上。";
      } else if (body.via === "wifi") {
        good = wifiOk;
        choice = !data.wifi ? "只走 WiFi，但 WiFi 未连接。" : wifiOk ? "将走 WiFi 推送。" : "只走 WiFi，但经 WiFi 连不上这个地址。";
      } else if (body.via === "4g") {
        good = wanOk;
        choice = !data.wan ? "只走 4G，但没有接入 4G。" : wanOk ? "将走 4G 推送。" : "只走 4G，但经 4G 连不上这个地址。";
      } else {
        good = data.choice === "wifi" ? wifiOk : data.choice === "4g" ? wanOk : false;
        choice =
          data.choice === "wifi" ? "将走 WiFi 推送。" : data.choice === "4g" ? "将走 4G 推送。" : "WiFi 和 4G 都连不上。";
      }
      const lines = [testLine("WiFi", data.wifi), testLine("4G", data.wan), choice];
      const on = last && last.wifi && last.wifi.active;
      if (body.wifiSsid && on !== body.wifiSsid) {
        lines.push(`WiFi 现在${on ? `连着 ${on}` : "未连接"}，不是热点 ${body.wifiSsid}：WiFi 这一路要保存、连上热点之后再测。`);
      }
      setMsg(lines.join("\n"), good ? "good" : "bad");
    } catch (e) {
      setMsg(`测试失败：${e}`, "bad");
    } finally {
      setBusy(false);
    }
  }

  async function waitForRestart() {
    // The old process answers for about a second before it exits.
    await new Promise((r) => setTimeout(r, 4000));
    for (let i = 0; i < 90; i++) {
      try {
        const res = await fetch("/api/myview", { cache: "no-store" });
        if (res.ok) {
          const st = await res.json();
          apply(st);
          fillLidar(st.lidar);
          return true;
        }
      } catch (_) {}
      await new Promise((r) => setTimeout(r, 2000));
    }
    return false;
  }

  async function save(ev) {
    ev.preventDefault();
    showErrors(null);
    const body = formBody();
    if (body.enabled && !body.host && !body.lanHost) {
      showErrors({ host: "启用推送前要先填服务器 IP" });
      return;
    }
    // The hotspot is another, or its password: the board's WiFi goes over to
    // it, and a page opened over the WiFi it was on goes with that.
    const was = (last && last.settings) || {};
    const on = last && last.wifi && last.wifi.active;
    const hotspot = body.wifiSsid !== (was.wifiSsid || "") || (body.wifiSsid && body.wifiPsk !== "");
    if (hotspot && body.wifiSsid && body.wifiSsid !== on) {
      const open = body.wifiPsk === "" && body.wifiSsid !== (was.wifiSsid || "");
      if (
        !window.confirm(
          `保存后本机 WiFi 会改连热点“${body.wifiSsid}”${open ? "（没有填密码，按无密码的热点去连）" : ""}。\n` +
            `${on ? `现在连着的是“${on}”。` : ""}如果你是经现在的 WiFi 打开本页的，连过去以后本页会断开，` +
            "要把电脑也连到那个热点、用板子的新地址重新打开。\n确定吗？"
        )
      ) {
        return;
      }
    } else if (hotspot && !body.wifiSsid && on === was.wifiSsid) {
      if (
        !window.confirm(
          `热点名称清空后，本机 WiFi 会离开热点“${on}”，回到本机原来配好的 WiFi。\n` +
            "如果你是经这个热点打开本页的，本页会断开。确定吗？"
        )
      ) {
        return;
      }
    }
    const lidarIp = $("lidarIp").value.trim();
    const running = ((last && last.lidar) || {}).runningIp || "";
    const lidarChanged = lidarIp !== "" && lidarIp !== running;
    if (
      lidarChanged &&
      !window.confirm(`雷达 IP 将从 ${running || "—"} 改为 ${lidarIp}。\n采集程序会重启（约 1 分钟），页面上已有的点云会清空。确定吗？`)
    ) {
      return;
    }
    setBusy(true);
    setMsg("正在保存…");
    try {
      const { ok, data } = await post("/api/myview", body);
      if (!ok) {
        showErrors(data.errors);
        setMsg("保存失败，请检查标红的项。", "bad");
        return;
      }
      apply(data);
      fillForm(data.settings || {});
      renderStatus(data);
      const s = data.settings || {};
      let pushMsg = s.enabled ? "MyView 推送设置已保存，几秒内用新设置重新连接。" : "MyView 推送已关闭。";
      if (hotspot) {
        const w = data.wifi || {};
        if (!s.wifiSsid) pushMsg += "\n热点已清空，本机 WiFi 回到原来的配置。";
        else if (!w.helper) pushMsg += `\n热点已保存，但主机上连热点的服务（lidar-wifi.service）没有在运行，不会去连 ${s.wifiSsid}。`;
        else pushMsg += `\n本机 WiFi 正在去连热点 ${s.wifiSsid}，结果看上面“热点”一行。`;
      }

      if (!lidarChanged) {
        setMsg(`已保存。${pushMsg}`, "good");
        return;
      }
      const r = await post("/api/lidar", { lidarIp });
      if (!r.ok) {
        showErrors(r.data.errors);
        setMsg(`${pushMsg}\n雷达 IP 没有保存，请检查标红的项。`, "bad");
        return;
      }
      if (!r.data.restarting) {
        setMsg(`已保存。${pushMsg}`, "good");
        return;
      }
      setMsg(`${pushMsg}\n雷达 IP 已改为 ${lidarIp}，采集程序正在重启，约 1 分钟…`);
      const back = await waitForRestart();
      setMsg(
        back
          ? `重启完成，雷达 IP 现在是 ${lidarIp}。如果迟迟没有点云，请检查网线和雷达 IP 是否正确。`
          : "板子还没响应，请稍后刷新页面。",
        back ? "good" : "bad"
      );
    } catch (e) {
      setMsg(`保存失败：${e}`, "bad");
    } finally {
      setBusy(false);
    }
  }

  $("lidarSn").addEventListener("input", (e) => {
    const sn = e.target.value.replace(/\D/g, "").slice(0, 2);
    e.target.value = sn;
    if (sn.length === 2) $("lidarIp").value = `${lidarPrefix()}.1${sn}`;
  });
  $("mvVia").addEventListener("change", showVia);
  $("mvPskShow").addEventListener("change", () => {
    $("mvPsk").type = $("mvPskShow").checked ? "text" : "password";
  });
  $("mvQuality").addEventListener("change", () => {
    showQuality();
    if ($("mvQuality").value === "custom") $("mvAdv").open = true;
  });
  $("recOn").addEventListener("change", toggleRecord);
  $("recClear").addEventListener("click", clearRecord);
  $("recKept").addEventListener("change", () => renderRecord(last && last.record));
  $("mvBtn").addEventListener("click", open);
  $("mvCancel").addEventListener("click", close);
  $("mvTest").addEventListener("click", testConn);
  form.addEventListener("submit", save);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.hidden) close();
  });

  refresh();
  setInterval(refresh, 3000);
})();
