# 定位可信度与浓烟：设备给 MyView 的 sight 消息

浓烟里 Mid-360 一个有效点都没有（2026-12-20 实测，见 README“浓烟”）。这时设备**不知道人在哪**，
它发出来的 `pose` 停在**进烟的位置**不动，朝向照常跟着陀螺转。不加说明的话，MyView 上看到的是
“一个人在门口站了十分钟”，指挥员会误以为他没进去。

所以设备另外发一条 `sight` 消息，分别说明可见性和定位可信度。MyView 除了显示下述 `quality` 外，还应：

1. **显示文字**：烟中 / 已出烟正在对回原图 / 已对回原图（或已另起新图）。
2. **标记最后可定位处**。仅在训练时将 `pdr.path` 画成独立的黄色虚线，显著提示“实际位置未知”。步数、路程、虚线都不能划定搜救范围。

- 设备侧：`scripts/sight.py`（判断）、`scripts/map_frame.py`（烟中停住位置、出烟后对回原图）、`relay/relay.py`（转发）。
- 参考实现：板子 `:8080` 页面已经在显示，代码是 `local_viewer/static/sight.js`（纯 three.js，
  不依赖页面其他部分，**MyView 可以直接拿去用**），文字和圈都在里面。
- 开关：`SIGHT_TO_MYVIEW`（默认 `true`）。不认识这条消息的旧版 MyView 收到了不处理即可，不会出错。

## 1. 消息

和 `pose`、`mapSession`、`walls` 一样，走同一条 WebSocket（`/ws/lidar?role=producer…`），**文本帧、JSON**。

烟中（每秒一条）：

```json
{
  "type": "sight",
  "v": 1,
  "session": "lidar-t6-mid360s-43-1796553552-0",
  "state": "blind",
  "t": 1797729430.5,
  "far": 0,
  "at": [1.02, 21.31, 0.12],
  "seconds": 83.4,
  "steps": 65,
  "walked": 28.3
}
```

出烟后、还没对回原图（每秒一条，多了 `out`）：

```json
{"type":"sight","v":1,"session":"…","state":"finding","t":1797729516.1,"far":8450,
 "at":[1.02,21.31,0.12],"seconds":85.1,"steps":65,"walked":28.3,"out":6.2}
```

对回原图之后（状态变化时立刻发一条；`last` 保留 10 分钟，以下旧消息示例省略 `quality`）：

```json
{"type":"sight","v":1,"session":"…","state":"clear","t":1797729523.0,"far":9120,
 "last":{"found":true,"seconds":85.1,"steps":65,"walked":28.3,"off":1.4,"ago":3}}
```

平时也可能是推算位置，例如：

```json
{"type":"sight","v":1,"session":"…","state":"clear","t":1797729550.0,"far":9120,
 "quality":{"level":"assisted","reason":"axis","horizontal":"steps","vertical":"weak","heading":"relative"}}
```

`quality` 可选，缺失表示未提供评估，不能默认正常。`level` 为 `tracking` 局部跟踪、`assisted` 辅助推算、
`limited` 定位受限、`lost` 位置未知或 `recovering` 定位恢复中。`reason` 为当前主要原因；
`horizontal`、`vertical`、`heading` 分别说明水平、高度、朝向的来源或限制，不是误差百分比。
沿通道 `steps` / `zero_speed` 是在用的约束，不代表证实了移动 / 静止。`conflict` 表示墙面测速和里程计冲突。
`height_conflict` 表示同一地图内几次经过相邻区域时，局部高差与输出高度不一致。此时 `level=limited`、
`vertical=unknown`，不要按高度确定楼层。水平来源单独读取 `horizontal`。提示消失不代表绝对高度已经校准。
`height_drift` 也按 `limited`、`vertical=unknown` 处理：长距离开阔行走后高度可能漂移，不能区分真缓坡与累积误差。
不据此改坐标或楼层。此风险随地图保留，乘梯、恢复和断流等状态优先显示，之后可能再次提示。
启用短时遮挡保护时，`obstructed`（`limited`）表示回波异常、可能被遮挡，`settling`（`recovering`）
表示正在等待连续稳定的激光观测。两者都可能出现在 `state=clear`，不等于已失明，也不应显示为正常跟踪。
不认识原因时按 `level` 提示即可，不能据此移动或冻结位置图标。
`SightLayer.quality(msg.quality)` 返回 `{label, text, color}`。状态提示优先于历史上的对图成功消息。

| 字段 | 含义 |
|---|---|
| `type` | 固定 `"sight"` |
| `v` | 协议版本，现在是 1。以后加字段不改版本号，不认识的字段忽略即可 |
| `session` | 属于哪张地图，和 `pose.session`、`mapSession.session` 是同一个字符串 |
| `state` | `"clear"` 激光可见，不保证定位正常；`"blind"` 看不见（烟中）；`"finding"` 又看得见了，正在把位置对回进烟前的图 |
| `t` | 设备时间（秒），仅供参考（板子没有时钟电池，可能不准） |
| `far` | 最近一帧里 0.5 m 以外的点数。平时 7000–14000，烟里是 0。仅供参考 |
| `at` | `[x, y, z]`，地图坐标，米：**进烟的位置**，也就是这段时间 `pose` 停住的地方。只在 `blind` / `finding` 时有；极少数情况（还没有地图就看不见了）没有这个字段 |
| `seconds` | 已经看不见多久（秒）。`finding` 时不再增加 |
| `steps` | 进烟后数到的步数（按加速度计数的，站着不动不计） |
| `walked` | 原始计步估算的路程（米），不是直线距离或界限；原地动作会高估，爬行、被抬行可能低估 |
| `pdr` | 可选，仅在 `blind` 且有 `at` 时提供。`status` 为 `estimate` 时 `path` 是从 `at` 开始的完整 `[x,y,z]` 数组（米），z 恒为入口高度。每条替换，不能追加到 `pose`、墙图或正式轨迹 |
| `out` | 只在 `finding` 时有：重新看得见已经多久（秒） |
| `last` | 上一次进烟是怎么结束的，结束后保留 10 分钟。没进过烟就没有这个字段 |
| `last.found` | `true`：对回了原图，位置接着原来的图走；`false`：出来的地方和原图对不上（出来的地方以前没走过），**另起了一张新图**——这时 `session` 会变，MyView 按 `mapSession` 的规矩清图 |
| `last.seconds` / `steps` / `walked` | 那一次在烟里的时长、步数、路程估计 |
| `last.off` | 对回原图时，人离进烟处的直线距离（米）。也就是“位置一下子跳了多远” |
| `last.ago` | 结束到现在多少秒 |

发送时机：

- 状态一变立刻发；
- `blind` / `finding` 期间每秒一条（`seconds`、`steps`、`walked` 在涨）；
- 带 `quality` 的 `clear` 每秒一条，旧版不带该字段的 `clear` 中继仍每 10 秒一次；
- 只采信当前 `session`；接收端用本地计时，3.5 秒未更新或连接断开就撤销上次可信度和推算虚线，提示位置未知。
  换图后重新等待，不因收到 `pose`、补发轨迹或 `last.found` 恢复定位状态。不要拿浏览器时间减设备 `t`；
- MyView 每次（重新）连上时，先发一条当前状态。
- **断网期间的 `sight` 不补发**（和 `status` 一样，过时的状态没有用）；`pose` 照旧补发，补上来的烟中那一段是停在 `at` 不动的。

## 2. 烟中 `pose` 是什么样的

| 阶段 | `sight.state` | `pose` |
|---|---|---|
| 进烟（约 0.5 秒内认出） | `blind` | 位置停在进烟处不动，朝向跟着陀螺转，10 Hz 照发 |
| 出烟，激光又看得见（约 1 秒内认出） | `finding` | 仍停在进烟处。设备在重启定位、和进烟前的图对位置，实测三次都是 13–14 秒 |
| 对上了 | `clear`，`last.found = true` | **跳到匹配位置**（跳 `last.off` 米）。`session` 不变，图不清 |
| 3 分钟还对不上 | `clear`，`last.found = false` | `session` 变了，新图从头开始 |

所以 MyView 画轨迹时注意：对上的那一下，前后两个 `pose` 之间隔着烟里走过的那一段，**不是人真的走了这条直线**。
现在 MyView 的规矩是相邻两点超过 2 m 就断开不连线，照旧就行；不到 2 m 的会连上一小段，无妨。

## 3. MyView 要显示什么

参考 `local_viewer/static/sight.js` 里的 `says(msg)`。仅当 `session` 一致、`state=blind`、有 `at` 且 `pdr.status=estimate` 时显示虚线。
`uncalibrated`（无可靠校准）、`drift`（超过 90 秒或累计推算 35 m）、`imu`（断流或异常）、
`vertical`（疑似高度变化，楼层未知）、`tilt`（倾角过大）、`unanchored`（尚未对回原图又失明），
以及 `pdr` 缺失、出烟、换图、超过 3.5 秒未更新时，清掉虚线。
`vertical` 是本次进烟期间曾有升降迹象的提示，可能延迟数秒，持续到出烟或推算中止；不表示当下正在走楼梯。不要据此切换楼层。
这些门槛不代表门槛内精度有保证。

| 情况 | 文字 | 颜色 |
|---|---|---|
| `blind`，有 `at` | 激光失效 1 分 23 秒 · 实际位置未知 · 图标停在失效处 · 黄虚线仅为惯导推算 · 约 65 步 | 红 |
| `blind`，没有 `at` | 激光看不见（浓烟或被遮住），还没有地图，位置无法给出 | 红 |
| `finding` | 已出烟，正在对回原图（6 秒）· 位置仍停在进烟处（烟中 1 分 25 秒） | 黄 |
| `clear`，`last.found`，`last.ago ≤ 60` | 已出烟，已对回原图（烟中 1 分 25 秒，对回时离进烟处 1.4 m） | 绿 |
| `clear`，`!last.found`，`last.ago ≤ 60` | 已出烟，周围和原图对不上：已另起一张新图（烟中 1 分 6 秒） | 黄 |
| 其他 `clear` | 不显示 | |

图上：`blind` / `finding` 且有 `at` 时，用固定大小的橙色圆环标记 `at`，不画路程圈。
`mapSession` 变了就清掉。建议人形图标这时也变个样子（变灰或闪烁），
因为它的位置是假的——这一条 `:8080` 页面没做。

用法（和 `walls.js` 一样）：

```js
const layer = new SightLayer(THREE, scene);
// 收到 {"type":"sight"} 时：
const say = layer.apply(msg);      // 画圈 / 清圈；say = null 或 {level, text}
banner.hidden = !say;
if (say) { banner.className = "sight " + say.level; banner.textContent = say.text; }
// mapSession 变了：
layer.clear();
```

`level` 是 `blind` / `finding` / `found` / `new`，配色见 `local_viewer/static/style.css` 的 `.sight`。

## 4. 要知道的限制

- **烟里人在哪个房间，设备不知道**。推算可能穿墙、判反方向，也可能漏掉位移。
- `blind` 也可能不是烟：激光窗口被布、手、墙整个挡住时一样是 0 个点。
- 出来的地方如果进烟前没走过（从另一个门出来、到了另一层），对不回原图，3 分钟后另起新图。
- 烟里坐电梯、上下楼梯不跟：`pose` 的高度也停在进烟时的高度。出来后对图只找进烟那层上下最近的几层。
