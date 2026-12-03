# MyView Lidar Bridge — ROS (NanoPC-T6 + Mid-360)

在 NanoPC-T6（RK3588）上跑 **Livox Mid-360 / Mid-360s** 官方驱动 + Point-LIO。**地图和轨迹留在板子上**，局域网浏览器只打开页面查看。

本仓库只支持 Livox（`livox_ros_driver2`，SDK `lidar_type: 8`）。默认按**单台**雷达配置。

## 拓扑

```
[Mid-360 192.168.1.1XX] ──网线──► [T6 ETH = 192.168.1.50]     雷达专网，无默认网关
                                        │
[笔记本 / 局域网] ──WiFi STA──► [T6] ──4G──► [MyView 云 /ws/lidar]
                                        │
                                   本机 SSH / 调试
```

- **电口**：只连一台 Mid-360
- **WiFi**：加入现有路由；笔记本打开 `http://<T6的WiFi IP>:8080` 看点云和轨迹
- **4G / MyView 云**：本版默认关闭（`MYVIEW_RELAY=false`）

## T6 前置条件

1. FriendlyElec **Ubuntu/Debian 64-bit** + Docker（不要用 FriendlyWrt）
2. 电口静态 IP **`192.168.1.50/24`**，**不要**默认网关
3. Mid-360 出厂 IP 为 `192.168.1.1XX`（XX = 序列号后两位），与电口同网段
4. WiFi STA 加入现场路由；4G 由 ModemManager / NetworkManager 拨号，作为默认路由
5. 在 **T6 本机** `docker compose build`（aarch64），不要在 x86 Windows 上构建

T6 两个电口的 `eth0`/`eth1` 可能随重启对调。用 PCI 路径或 MAC 做 udev 固定名，再写进 `.env` 的 `LIDAR_INTERFACE`。

若现场 WiFi 也是 `192.168.1.0/24`，和雷达网段冲突。用 Livox Viewer 2 把雷达改到例如 `192.168.10.1xx`，电口改 `192.168.10.50`，并同步改 `.env` 的 `LIDAR_IP` / `PC_IP` / `LIDAR_SUBNET`。

## 还要在 T6 上做的（软件已在仓库里）

| 必须现场做 | 一键脚本能否代劳 |
|------------|------------------|
| 刷 Ubuntu/Debian 64-bit（不要 FriendlyWrt） | 否，先刷机 |
| 装 Docker、构建镜像（首次 20–40 分钟，要能访问 github） | **能** |
| 电口 `192.168.1.50/24`、无默认网关 | **能**（NetworkManager） |
| 把 `LIDAR_IP` 写成这台雷达的 `192.168.1.1XX` | 脚本参数，你填序列号后两位 |
| WiFi 加入现场路由 | 可选参数 `--wifi-ssid` / `--wifi-psk` |
| 开机自启 | **能**（systemd） |
| T6 双电口对调时钉死网卡名 | 脚本会 ping 雷达认口；不稳再用 udev |
| 真机校准、浏览器看图 | 否，上电后打开页面 |

github 被墙时加 `--mirror`，或在 `.env` 里换镜像仓库。

## 一键安装（在 T6 上）

把仓库拷到板子后：

```bash
cd lidar-bridge-ros
sudo ./scripts/install-t6.sh --lidar-ip 192.168.1.1XX
# 可选一并配 WiFi：
# sudo ./scripts/install-t6.sh --lidar-ip 192.168.1.1XX \
#   --wifi-ssid 现场SSID --wifi-psk '密码'
```

脚本会：写 `.env`、装 Docker、配雷达电口、构建并启动容器、打开 systemd。结束后看打印的 `http://<WiFi IP>:8080`。

检查：

```bash
./scripts/preflight-t6.sh
docker compose logs -f
```

### 手动部署（不用脚本时）

```bash
cp .env.example .env
nano .env          # 至少改 LIDAR_IP
docker compose build
docker compose up -d
```

成功日志示例：

```
[entrypoint] LAN/WiFi ready on wlan0
[entrypoint] starting on-board viewer http://0.0.0.0:8080/
[entrypoint] Mid-360 ready
[entrypoint] pipeline ready — Mid-360 stack calibrated
```

校准完成前不要移动设备。同一 WiFi 下的电脑浏览器打开：

```
http://<T6的WiFi IP>:8080
```

页面只读。断线或刷新会重新拉取板上**当前**地图和轨迹，不会把旧帧和新帧拼在一起。

### 4. 局域网查看

1. 笔记本连同一 WiFi
2. 浏览器打开 `http://<T6的WiFi IP>:8080`
3. 等页面显示「里程计就绪」后再移动设备

本机预览（无雷达时）：`cd local_viewer && pip install -r requirements.txt && python server.py --demo`

### 5. 诊断

```bash
ip -br addr
ip route
ping -I <LIDAR_INTERFACE> <LIDAR_IP>
ip route get <LIDAR_IP>          # 必须走电口
ip route get 8.8.8.8             # 必须走 4G
curl -I https://<MyView主机>:3000
```

## 注意事项

- 轨迹来自 Point-LIO `/pointlio/odom`，不是 IMU 积分
- relay 转发世界系 `/pointlio/cloud_registered`，不要改回原始 `/livox/lidar`（坐标系对不上）
- `network_mode: host` + `NET_ADMIN`，才能改主机路由
- 断网时 pose 默认落盘续传；点云默认不缓存（`RELAY_OFFLINE_CLOUD=false`）
- 地图 session：Point-LIO 每次重启会重新定基，前端看到 `mapSession` 应变应清空再画
- Mid-360 断线重连后 watchdog 会重启驱动和 Point-LIO（会换 session）
- 坐电梯（`ELEVATOR_GUARD`，试验功能，默认 `false`）：`scripts/map_frame.py` 用 IMU 认出电梯启动，在轿厢里重启 Point-LIO，
  高度按加速度计积分，新旧坐标系接在一起，**不换 session**，各楼层按真实高度叠在同一张图里。
  - 识别：加速度计感到电梯启动的推力，同时 Point-LIO 没看到升降、激光看到的空间只有轿厢大小（`ELEVATOR_CAR_MAX_M`）。
    不要求佩戴的人站着不动：
    - 启动时人站稳（没翻动设备、没迈步；原地转身不算）：当场认出，在轿厢里重启 Point-LIO。
    - 启动时人在动：当场不认，等电梯停下、一去一回两次推力对上了再补认。这时不重启 Point-LIO
      （门马上要开，重启的 4 秒里走的路会丢），只把高度改过来，所以这一层不会画到上一层上，但 Point-LIO 自己的地图里
      两层仍在同一高度，直到下一次乘梯重启为止。轨迹的高度在随后 2–4 秒里一步步走到新楼层（每帧最多 0.4 m），
      所以楼层之间有一段竖直轨迹，只是画在电梯停下的时刻，不是乘梯过程中。
    - 途中在轿厢里走动不算出轿厢（离起点超过轿厢大小、或激光看到的空间变大才算）。人一直在动、看不出停止的推力时，
      速度降下来满 4 秒或人走出轿厢就认定已停。
  - 朝向不信轿厢里的 Point-LIO（实测进出轿厢门各会偏 2–7°）：取进轿厢前最后一个位姿的朝向，用陀螺仪
    （零偏在轿厢外对着 Point-LIO 自动学）带过整段乘梯，出轿厢后在外面走满约 8 秒再对到新实例上；这 8 秒只出轨迹不出点云。
  - 摆平：新实例的坐标系是接在旧实例最后一个位姿上的，那个位姿歪多少，新图就跟着歪多少。所以从新实例起来 2 秒后到对朝向的那一刻
    （最多取最后 15 秒），把加速度计按位姿转到图里取平均，减掉人自己的加减速（这段时间首尾速度之差，由位姿算），剩下的就是重力方向；
    对朝向的同时绕设备所在位置把新图转到重力朝正下。不足 5 秒的数据不用，量出超过 10° 不采信。只在乘梯重启之后做一次：
    点云发出去之后再转，已经画出的墙不会跟着动。
  - 回到画过的楼层：每层记下墙的平面格子和天花板高度。“楼层”按设备在图里的高度分（相差 1.2 m 以内算同一层），
    不管是坐电梯还是走楼梯到的；楼梯间会被分成几段。电梯停在已知楼层时，出轿厢约 8 秒后
    用当时看到的墙在旧图上找位置（平移 ±1.5 m、转 ±5°），再走 10 秒后用更大范围精对一次（平移 ±2.5 m、转 ±3°），同时用天花板对高度和倾斜
    （倾斜超过 10° 不采信）；
    转角找到范围边上或对不上时，再放宽找一遍（第一次到 ±12°，精对到 ±6°；这一遍多花约 0.7 秒，期间轨迹会顿一下）；
    这 10 秒的点云攒着，对完合成一帧发出。对不上（重合不到 60%，比如从另一部没去过的电梯厅出来）就保持推算结果。
  - 验证情况：两趟实录重放（9↔7 楼 264 m、9↔6 楼 198 m，各坐两次电梯）。不处理时终点离起点 10.7 m；只靠推算是
    0.6–1.3 m、回到本层的图转了 2–3° 有重影；加上“对回旧图”后终点 0.09 / 0.14 m，墙与原图重合。
    实地：只靠推算的版本走过一趟（9↔6 楼，终点 0.59 m）。带“对回旧图”的版本走过两趟 9→7→6→9 楼：第一趟第一段电梯
    启动时人正转身，没认出来，7 楼画到了 9 楼上；改成转身不算之后的第二趟（179 m）三段都认出
    （−7.36 / −3.67 / +11.07 m），回到 9 楼对回了旧图，终点离起点 0.18 m。那一趟对回旧图时第一次转了 5.0°（正好是当时搜索范围的上限），
    第二次又转 2.5°、倾斜 2.9°：坐三段电梯、中间走两层之后，推算的朝向偏了约 7.5°。之后才加了上面“放宽找一遍”，
    它只在合成数据的测试里验证过（偏 7.5°、11° 能找回，别的地方仍对不上），没有实录可重放。
    走楼梯 + 电梯实地走过一趟（9 楼走楼梯到 7 楼、电梯到 5 楼、电梯回 9 楼，约 290 m）：当时楼层是按电梯升降累加来认的，
    走楼梯下的两层没算进去，回到 9 楼被当成没到过的新楼层，没有对回旧图，终点离起点 3.1 m。改成按高度认楼层、
    精对的平移范围从 ±0.8 m 放到 ±2.5 m、倾斜上限从 4° 放到 10° 之后，用那趟的原始录包重跑：终点离起点 0.10 m（还没再实地走）。
    那趟回到 9 楼时推算偏了约 4°、1.5 m，新实例的图还倾斜了约 5°（10 m 外高度差 0.9 m）。
    倾斜的来历用那趟录包查过：下两层楼梯后 Point-LIO 自己的图已经歪了 2.4°（7 楼平地走一圈，设备高度变了 0.73 m；
    加速度计量出的也是这个坡度，朝哪边走都一样），之后每个新实例都接着这个歪下去。加上“摆平”后同一录包重跑两遍：
    5 楼（第一次到）量出 2.6° / 2.9° 并转掉，之后在 5 楼走动时设备高度的坡度从 1.5° 降到 0.5° / 0.6°；
    回到 9 楼时天花板还要再纠 1.8° / 1.6°（不摆平是 2.7° / 3.3°），终点离起点 0.10 / 0.11 m（和之前一样）。还没实地走。
    摆平管不到的：一是没坐电梯时 Point-LIO 自己歪掉的部分（上面 7 楼那 2.4° 还在）；二是新实例出轿厢后头 10–20 秒里
    图自己还会再弯 1–2°（三遍重跑都有），已知楼层靠天花板纠回，第一次到的楼层这一段会留下。
    量重力本身的误差：在没歪的那段图上，6 秒窗口多数在 0.4° 以内、最差 1.2°，12 秒窗口 0.3° / 0.9°。
    “停下后补认”实地走过一趟（9→8→5→9 楼，人在轿厢里一直走动）：三段全是补认，−3.34 / −11.76 / +14.43 m
    （按层高 3.68 m 应为 −3.68 / −11.03 / +14.70，差 0.3–0.7 m），回到 9 楼户型对齐，终点离起点 0.04 m；
    但那趟高度是一步跳过去的，楼层之间没有竖直轨迹，之后才改成逐步走过去，用那趟的原始录包重跑验证过。
    在轿厢里走动没有实测，是把实录的走路 IMU（4 趟、约 45 分钟）叠上模拟的电梯加速度来验证的：全程在走 40 次认出 39 次
    （都是停下后补认），高度误差中位 0.21 m、最大 0.74 m；站稳启动、之后一直走 20 次全部认出，中位 0.24 m、最大 0.99 m；
    把所有地方都当成轿厢大小重放这 4 趟，没有一次误判。没验证的：Point-LIO 在轿厢里重启时人正在走
    （那 4 秒里走的路会丢，最多一个轿厢的大小；回到画过的楼层会被对回去）。中途停层、货梯、扶梯都没测过。
    第一次到的楼层没有旧图可对，和上一层之间朝向仍可能差 1–2°、位置差 0.3 m。
  - 调试：`watch`（只记日志不动作）+ `ELEVATOR_LOG_DIR` 录一趟，`python3 scripts/replay_ride.py data/elevator-log/ride-*.csv`
    看识别；`LIDAR_BAG_DIR` 录原始数据，`scripts/replay-walk.sh` 把整趟重跑一遍（见脚本开头）。
- 网页和 MyView 收到的点云按 `CLOUD_OUT_VOXEL_M`（默认 0.4 m）每帧抽稀；Point-LIO 定位仍用 `LIO_FILTER_*`（0.2 m）。
- 构建时 github 克隆失败：在 `.env` 里换镜像仓库，或可信网络下 `GIT_SSL_NO_VERIFY=1`

## 架构

```
┌──────── docker (host network) ──────────────────┐
│  roslaunch bringup.launch                         │
│    livox_ros_driver2 → /livox/lidar /livox/imu    │
│    point_lio         → /pointlio/odom             │
│                      → /pointlio/cloud_registered │
│   （ELEVATOR_GUARD 开启时经 map_frame.py 转发）    │
│  local_viewer → http://<WiFi IP>:8080（主显示）     │
│  relay.py → MyView /ws/lidar（可选，默认关）        │
└───────────────────────────────────────────────────┘
```

## 参考

- [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2)
- [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2)
- [Point-LIO](https://github.com/hku-mars/Point-LIO)
- [NanoPC-T6 Wiki](https://wiki.friendlyelec.com/wiki/index.php/NanoPC-T6)
