# OmniSDR

基于 Python、PyQt5、PyQtGraph 与 RTL-SDR 的桌面多制式软件无线电（SDR）接收与 1090 MHz ADS-B 航空雷达应用。

采用**通用无线电**与 **1090 MHz ADS-B** 双模式界面架构，面向 Windows 平台。

便携版下载
1. 前往仓库右侧 **Releases** 页面，下载 `OmniSDR-win64-portable.zip`；
2. 解压到任意不含中文特殊符号的本地目录，双击 `OmniSDR.exe` 即可运行；
3. 首次连接 RTL-SDR 硬件时，请确保已用 [Zadig](https://zadig.akeo.ie/) 安装 WinUSB 驱动。

---

## 主要功能

### 通用无线电模式
- **多制式实时解调**：支持 `AUTO`（自动调制识别 AMR）、`WFM`、`NFM`、`AM`、`USB`、`LSB`、`CW`、`DMR`
  - **WFM**：内置 57 kHz RDS 解码（台名 PS、节目类型 PTY、文本 RT、交通广播 TP/TA、时钟 CT 与备用频率 AF）及立体声导频检测
  - **NFM**：可调解调带宽（5–80 kHz）与实时 CTCSS 亚音检测
  - **DMR**：通过本地 TCP/UDP 桥接 `dsd-fme` 实现免虚拟声卡实时明文语音解调、闭环符号时钟跟踪及色码（CC）/ 时隙 / 源目 ID / 明密文状态识别
- **频谱与瀑布图**
  - 9 档硬件采样率滑块调节（`240 kS/s` – `3.072 MS/s`，精确 48 kHz 整数倍多相抽取）
  - 逐位点击 / 滚轮调频（`GGG.MMM.KKK.HHH`）与信道步进吸附
  - 频谱显示上下限双滑块、峰值保持（Max Hold）、FFT 平滑、5 套瀑布图配色、中国/ITU 波段标注与收藏书签叠加
- **音频滤波与输出**
  - 频谱语音降噪（DNR）、`50 / 75 µs` 去加重、高通 / 低通滤波、中频脉冲噪声消除（IF NB）
  - 支持多音频输出设备热切换（扬声器 / 耳机 / 虚拟声卡）
- **扫频、热力图与收藏**
  - 支持带内巡航、区间跳频扫描、收藏频点轮询，内置常见本振杂散抑制与黑名单
  - 实时统计活跃频点并生成 1D/2D 活跃热力图，支持导出 CSV 与图像
  - 主动收藏频率、备注编辑与批量删除
- **录制、合并与离线 IQ 回放**
  - 支持静噪触发录、手动直录与后台多路并发触发录
  - 可选保存 WAV 音频、信道复数 IQ（`.cf32`）、宽带原始 IQ（`.cu8`）或双录
  - 支持勾选录制文件按时间合并，以及加载 `.cu8` / `.cf32` 离线 IQ 文件拖动回放

### 1090 MHz ADS-B 航空雷达模式
- 切换至 `ADS-B` 模式后自动切换专用侧边栏与雷达航图，使用顶部共用启动按钮锁定 `1090.000 MHz / 2.400 MS/s`
- 内置 1090 MHz Mode-S / ADS-B 112-bit 报文解码（CRC-24 校验与 1-bit 纠错、CPR 位置解算、高度、地速、航向、升降率、应答机与航司识别）
- 原生 `QPainter` 航图（支持深色/浅色在线底图瓦片缓存与离线网格），提供高度分层配色、航迹线、测距圆环、主要机场标注、目标筛选与 CSV 导出

---

## 环境与硬件要求

- **操作系统**：Windows 10 / 11 (64-bit)
- **SDR 硬件**：RTL-SDR（RTL2832U + R820T / R820T2 / R828D），需使用 [Zadig](https://zadig.akeo.ie/) 安装 WinUSB 驱动
- **Python**：3.10 及以上（推荐 3.12）

---

## 安装与运行

### 方式一：下载便携版（推荐普通用户，免安装 Python）

1. 前往仓库右侧 **Releases** 页面，下载 `OmniSDR-win64-portable.zip`；
2. 解压到任意不含中文特殊符号的本地目录，双击 `OmniSDR.exe` 即可运行（已内置 `rtlsdr.dll` 与 `libusb-1.0.dll`）；
3. 首次连接 RTL-SDR 硬件时，请确保已用 [Zadig](https://zadig.akeo.ie/) 安装 WinUSB 驱动。

### 方式二：从源码运行（开发者）

#### 使用 radioconda（推荐）

[radioconda](https://github.com/ryanvolz/radioconda) 已内置 `librtlsdr`（`rtlsdr.dll`）、`PyQt5`、`numpy`、`scipy` 等核心依赖：

```powershell
# 1. 安装 pyqtgraph（若尚未安装）
pip install pyqtgraph

# 2. 启动程序（或直接双击 launch_omnisdr.bat）
python main.py
```

#### 使用标准 Python 环境

```powershell
# 1. 安装 Python 依赖
pip install -r requirements.txt

# 2. 提供 rtlsdr.dll（任选其一）
#   a) 将 rtlsdr.dll 及 libusb-1.0.dll 放入项目根目录的 bin/ 文件夹
#   b) 将 librtlsdr 所在目录加入系统 PATH
#   c) 设置环境变量 OMNISDR_RTLSDR_DLL 指向 rtlsdr.dll 或其目录

# 3. 启动
python main.py
```

### 自行构建 Windows 便携版

```powershell
pip install pyinstaller
powershell -ExecutionPolicy Bypass -File .\build_release.ps1
```

产物将输出至 `dist/OmniSDR-win64-portable.zip`。

### 可选：启用 DMR 实时语音解码

DMR 模式依赖开源项目 [dsd-fme](https://github.com/lwvmobile/dsd-fme)（未包含在本仓库中）。若需收听明文 DMR 语音，请下载 Windows 便携版 `dsd-fme` 并任选以下方式之一配置：

1. 将 `dsd-fme.exe` 及同目录依赖 DLL 放入 `tools/dsd-fme/` 目录；
2. 或设置环境变量 `OMNISDR_DSD_FME` 指向 `dsd-fme.exe`（或其所在目录）；
3. 或将其加入系统 `PATH`。

未配置 `dsd-fme` 时，其余模拟解调、频谱瀑布图、扫频、热力图与 ADS-B 功能均可正常使用。

---

## 项目结构

```text
.
├── main.py                 # 应用入口
├── launch_omnisdr.bat      # Windows 源码启动脚本（自动探测 Python/radioconda）
├── build_release.ps1       # Windows 便携版一键打包脚本（PyInstaller）
├── requirements.txt        # Python 依赖列表
├── assets/
│   └── omnisdr.ico         # 应用多分辨率图标
├── packaging/
│   ├── omnisdr.spec        # PyInstaller --onedir 打包配置
│   └── make_icon.py        # 图标生成脚本
├── core/
│   ├── paths.py            # 源码 / 冻结打包统一路径解析（APP_DIR / RESOURCE_DIR）
│   ├── sdr_device.py       # RTL-SDR ctypes 驱动与多采样率控制
│   ├── dsp_pipeline.py     # 流式多相抽取信道化、FFT PSD 与杂散抑制
│   ├── engine.py           # 主 DSP 调度引擎（解调、AMR、扫频、录制、ADS-B）
│   ├── demod_analog.py     # WFM / NFM / AM / USB / LSB / CW 解调器
│   ├── demod_dmr.py        # DMR TCP/UDP 实时解码与离线 RANSAC 解码
│   ├── rds_decoder.py      # 57 kHz FM RDS 解码器
│   ├── adsb_decoder.py     # 1090 MHz ADS-B 报文与 CPR 位置解码器
│   ├── amr_classifier.py   # 自动调制识别（AMR）与 CTCSS 检测
│   ├── audio_dsp.py        # 频谱语音降噪（DNR）、高/低通与中频脉冲抑制（NB）
│   ├── audio_out.py        # Windows winmm.dll 低延迟流式音频输出
│   ├── iq_file_source.py   # .cu8 / .cf32 离线 IQ 文件回放源
│   ├── scanner.py          # 扫频状态机、黑名单与收藏管理
│   ├── activity_heatmap.py # 活跃频点统计与 2D 热力图引擎
│   ├── recorder.py         # 触发录制、后台多路录制与文件合并
│   ├── bandplan.py         # 中国 / ITU 频段用途划分表
│   └── settings.py         # 本地配置持久化（settings.json，运行时自动生成）
└── ui/
    ├── main_window.py      # 主窗口（无线电 / ADS-B 双模式界面）
    ├── adsb_map.py         # 原生 QPainter ADS-B 航图组件
    ├── widgets.py          # 逐位调频器、折叠卡片与 macOS 风格样式代理
    └── icons.py            # 2x HiDPI 单色矢量线性图标库
```

> 运行后生成的 `settings.json`、`favorites.json`、`recordings/`、`_tile_cache/`、`_tmp/` 均已在 `.gitignore` 中排除，不会随代码提交。

---

## 合规说明

本项目仅用于无线电信号处理学习与**纯被动接收监听**，不具备发射功能，也不包含对任何加密通信的破解能力。使用前请遵守所在国家与地区的无线电管理法律法规。

## License

[MIT](LICENSE)
