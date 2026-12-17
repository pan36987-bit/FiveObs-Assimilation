# FiveObs V1.0 ｜ 多源观测循环同化与数值预报系统

## 1　系统简介

FiveObs 是基于 WRF 模式的多源观测循环同化与数值预报系统。系统每 6 小时利用最新观测更新模式状态，生成三维分析场，并以此为初值开展预报。每轮预报的终点场作为下一轮同化的背景场。

系统通过 WRFDA 三维变分同化地面自动气象站、微波辐射计、风廓线雷达和探空资料。同时，系统结合 PAMTRA 正演模型和一维变分方法，利用毫米波测云雷达反射率观测估计水凝物增量，并将通过质量检验的增量写入三维分析场。

用户通过总控脚本 `pipeline.py` 设置预报时段、资料路径和输出选项。系统自动完成观测预处理、资料同化、侧边界更新及数值预报，并可生成同化前后的观测拟合报告。

## 2　系统输入与输出

全文时间均为 UTC。相对路径以 `pipeline.py` 所在目录为基准。

### 2.1　输入

| 资料 | 存放位置 | 格式及内容 |
|---|---|---|
| 首轮背景场 | `WRF_DATA_ROOT` 及其子目录 | WRF NetCDF，`wrfout_d01*` 或 `wrfinput_d01*`，有效时间与首轮同化时刻一致 |
| 侧边界条件 | `WRF_DATA_ROOT` 及其子目录 | WRF NetCDF，`wrfbdy_d01*`，连续覆盖整个预报时段 |
| 地面自动气象站 | `obs/AWS/` | CSV，站压、气温、相对湿度及风 |
| 微波辐射计 | `obs/MWR/` | TXT 或 CSV，温度和相对湿度反演廓线 |
| 风廓线雷达 | `obs/WIND/` | ROBS 文本或 CSV，风向和风速廓线 |
| 探空 | `obs/SOUND/` | 分层 CSV，气压、温度、湿度及风 |
| 毫米波测云雷达 | `obs/RADAR/` | RSTM 二进制文件或 CSV，等效雷达反射率廓线 |

### 2.2　输出

| 产品 | 每轮输出目录内的位置 | 格式及生成条件 |
|---|---|---|
| 三维分析场 | `conventional.nc`、`wrfvar_output` | NetCDF，分别保存常规观测分析场和最终分析场 |
| 水凝物分析廓线 | `analysis_<站号>.csv` | CSV，仅对通过验收的云雷达站点输出 |
| 预报初始场与侧边界 | `wrfinput_d01`、`wrfbdy_d01` | NetCDF，每轮积分前生成 |
| 逐时预报场 | `forecast/wrfout_d01_*` | NetCDF，每小时一个文件 |
| 结果检查与分析场拟合 | `verification/check/`、`verification/fit/` | HTML 报告、CSV 统计表及拟合图，按第 8 节参数生成 |

## 3　输入资料格式规范

### 3.1　模式场

系统在 `WRF_DATA_ROOT` 下递归检索模式文件，并读取 NetCDF 内的 `Times` 确定有效时间。首轮优先使用单时次 `wrfout_d01*`，也可使用同一时刻的 `wrfinput_d01*`。从 06 UTC 或 18 UTC 独立起报时，同样需要对应时刻的背景场。后续轮次直接读取上一轮的终点场。

本试验采用的云雷达误差统计对应江苏区域 `d01` 的 **64 个原生模式层**。请保留完整的 WRF 模式文件，包括网格与地形、气压与位势、温湿度、风场、土壤温度和五类水凝物。

侧边界文件必须与模式网格、投影和边界宽度匹配。各轮可共用覆盖多个时段的边界文件。系统从外部文件中提取本轮所需记录，并在副本上更新侧边界。WPS 和 `real.exe` 的前处理工作应在首次运行前完成。

### 3.2　观测目录与原始格式

目录名称区分大小写。各目录可按日期、站号分层组织。站点数量由输入资料确定，无需预设站号列表。

| `OBS` 下的目录 | 仪器及类型码 | 文件结构与同化量 |
|---|---|---|
| `AWS/` | 地面自动气象站 `aws` | CSV，每站每时刻一条地面记录，包含站压、气温、相对湿度及风等 |
| `MWR/` | 微波辐射计 `mwr` | 首部标识为 `MWR` 的 TXT 反演廓线，类型 11 为温度，13 为相对湿度。亦支持分层 CSV。系统使用反演量，不直接同化亮温 |
| `WIND/` | 风廓线雷达 `wind` | 首部标识为 `WNDROBS` 的 ROBS 文本或分层 CSV。各层风向与风速成对提供 |
| `SOUND/` | 探空 `tk` | 多层 CSV，同站同一时刻每层一行，记录气压、高度、温湿度和风 |
| `RADAR/` | 毫米波测云雷达 | 文件头为 `RSTM` 的江苏原始 BIN 或每个距离门一行的 CSV。观测量为等效雷达反射率因子 |

四类常规资料亦可合并为 `obs/incoming/YYYYMMDD/` 下的标准表格，或提供 `obs/YYYYMMDD.little_r`、`obs/YYYY/YYYYMMDD.little_r`。同类同站报告依次优先选取 `incoming`、仪器目录、日文件中的记录，同一优先级内选取时间窗内距同化时刻最近的报告。跨日时间窗应覆盖相邻日期。其他厂商的二进制编码需先转换为受支持的格式。

### 3.3　观测数据表的字段与单位

建议采用 UTF-8 编码、英文逗号分隔和首行字段名。缺测项留空。以下示例取自随包模板，示例时间仅用于说明格式。

**常规资料**　[完整模板](examples/conventional.csv)

```csv
kind,site,time_utc,lat,lon,station_elevation_m,height_msl_m,pressure_hpa,temp_c,rh_pct,speed_ms,direction_deg
aws,58027,2025-03-02T12:00:00Z,34.2872,117.1586,10,,1002,12,80,3,110
tk,58027,2025-03-02T12:00:00Z,34.2872,117.1586,10,100,998,11,75,4,110
tk,58027,2025-03-02T12:00:00Z,34.2872,117.1586,10,200,985,10,77,6,120
wind,58026,2025-03-02T12:00:00Z,34.3942,118.0189,30,300,,,,7,95
mwr,58026,2025-03-02T12:00:00Z,34.3942,118.0189,30,300,980,8,75,,
```

| 字段 | 定义与单位 |
|---|---|
| `kind, site, time_utc` | 类型码、站号、UTC 时间。时间示例为 `2025-03-02T12:00:00Z` |
| `lat, lon` | 纬度、经度，十进制度，北纬和东经为正 |
| `station_elevation_m, height_msl_m` | 站点海拔、观测层海拔，单位 m。廓线应提供海拔高度或气压 |
| `pressure_hpa, temp_c, rh_pct` | 气压（hPa）、气温（℃）、相对湿度（%） |
| `speed_ms, direction_deg` | 风速（m/s）、气象风向（°） |

**云雷达资料**　[完整模板](examples/radar.csv)

```csv
site,time_utc,lat,lon,height_agl_m,ze_dbz,frequency_ghz
58150,2025-03-02T12:00:00Z,33.748055,120.300835,900,-12,35.002
58150,2025-03-02T12:00:00Z,33.748055,120.300835,930,-14,35.002
```

站号、时间与经纬度采用相同定义。`height_agl_m` 为距地高度（m），与常规廓线的海拔高度基准不同。`ze_dbz` 为反射率（dBZ），`frequency_ghz` 为工作频率（GHz）。原始 BIN 的站点位置与观测时间从文件内部读取。
## 4　输出产品与数据解释

默认批次目录为 `cycles/<首轮YYYYMMDDHH>/`。启用云雷达时，各轮产品位于批次目录的 `run_<同化YYYYMMDDHH>_cloud/`。例如，3 月 1 日 00 UTC 起报批次的 06 UTC 分析场为 `cycles/2025030100/run_2025030106_cloud/wrfvar_output`。无扩展名的模式场仍采用 NetCDF 格式。

| 轮次目录内路径 | 格式 | 物理含义或用途 |
|---|---|---|
| `fg` | NetCDF | 本轮背景场 |
| `conventional.nc` | NetCDF | 四类常规资料经 WRFDA 处理后的三维分析场 |
| `wrfvar_output` | NetCDF | 应用有效云雷达水凝物增量后的最终三维分析场 |
| `wrfinput_d01`、`wrfbdy_d01` | NetCDF | 本轮 WRF 积分使用的初始场与侧边界条件 |
| `forecast/wrfout_d01_*` | NetCDF | WRF 预报场，文件名时间为模式有效时间 |
| `profile_<站号>.csv`、`analysis_<站号>.csv` | CSV | 逐层背景廓线及验收通过的分析廓线，`bg_dbz` 和 `analysis_dbz` 为背景与分析的模拟反射率 |
| `radar_stations.csv`、`increments.csv` | CSV | 逐站处理状态和逐变量、逐格点、逐层写入记录 |
| `cloud_radar/analysis_summary_*.json`、`cloud_radar/analysis_cost_trace_*.csv` | JSON、CSV | 一维变分验收结果及迭代代价序列 |
| `observations.sources.csv`、`observations.little_r`、`ob.ascii` | CSV、定宽文本、ASCII | 常规观测来源、统一格式观测及 OBSPROC 输出 |
| `boundary_source.json`、`COMPLETE.json` | JSON | 边界来源及单轮完成标记 |

廓线中的 `*_bg_g_m3` 和 `*_analysis_g_m3` 分别表示背景与分析水凝物质量浓度（g/m³）。程序依据干空气密度将其差值换算为混合比增量，更新 `QCLOUD`（云水）、`QICE`（云冰）、`QRAIN`（雨水）、`QSNOW`（雪）及 `QGRAUP`（霰）。`increments.csv` 中 `old_kgkg` 和 `new_kgkg` 的单位均为 kg/kg，二者之差为实际增量。记录条数不能直接解释为独立水平格点数。

## 5　同化方法与循环结构

![五源观测同化与六小时循环预报流程](docs/cycle.png)

**常规观测同化**　程序将四类常规观测转换为 LITTLE_R 格式，经 OBSPROC 预处理后，由 WRFDA 执行三维变分同化。默认采用 CV3 背景误差统计文件 `be.dat.cv3` 和观测误差表 `obserr.txt`。微波辐射计反演廓线与探空均按 FM-35 TEMP 接入。各仪器的输入数量可由来源清单追溯，质控后实际采用的观测量需结合 WRFDA 诊断核实。

**云雷达同化**　程序在同一背景场中提取各站最近格点的模式廓线，将雷达观测在线性反射率空间聚合至模式层，再利用 PAMTRA 正演和一维变分求解水凝物增量。`cloud_radar/` 包含求解程序，运行时从该目录读取另行提供的江苏区域 NMC 背景误差协方差及逐层观测误差统计。更换垂直网格、区域、仪器或微物理方案时，应重新评估这些统计量的适用性。

**分析场合并与预报**　程序将通过验收的水凝物增量写入常规分析场。同一格点、同一层存在多个有效增量时，按水凝物类别分别取算术平均。若无廓线通过验收，系统记录 `NO_CLOUD_UPDATE`，并以常规分析场继续预报。每轮只进行一次 WRF 积分。预报终点若不再同化，无需提供该时刻的观测。

## 6　安装与运行环境

从 GitHub 下载并解压源码，进入包含 `pipeline.py` 的目录。源码仓库仅附 CSV 格式示例。运行前请按第 3 节准备观测和 WRF 资料，并将与模式层匹配的两个预计算文件放入 `cloud_radar/`。

- `nmc_four_category_B.npz`
- `R_diagonal_native_wrf_level.npz`

程序直接使用集群已有的 WRF、WRFDA、MPI、NetCDF 和 PAMTRA 环境。请将 `ENV` 指向计算节点可加载的 Bash 环境脚本，核对 `WRF`、`WRFDA`、`PAMTRA_PATH` 和 `MATHLIB`。首次部署 PAMTRA 时，请参阅 [PAMTRA 官方安装教程](https://pamtra.readthedocs.io/en/latest/installation.html)。

Python 依赖包括 `numpy`、`pandas`、`scipy`、`netCDF4`、`f90nml`、`matplotlib` 和 `pyPamtra`。其中 `f90nml` 已随包提供，`pyPamtra` 由 PAMTRA 环境提供。仅在常规 Python 依赖缺失时，在目标环境中执行 `python3 -m pip install -r requirements.txt`。

## 7　试验配置与执行

### 7.1　总控参数

在 `pipeline.py` 顶部修改下列参数。示例使用安装目录内的 `wrf_data/`。如已在集群保存模式资料，可直接将 `WRF_DATA_ROOT` 指向实际目录。随包脚本保留江苏试验原有路径设置。

```python
START_UTC = "20250301"            # 首日或首轮同化时刻，采用 UTC
END_UTC = "20250301"              # 末日或预报终点，与起始时间使用相同位数
WRF_DATA_ROOT = BASE / "wrf_data" # 背景场和侧边界文件的共同根目录
OBS = BASE / "obs"                # 五类观测的根目录
RADAR = OBS / "RADAR"             # 毫米波测云雷达资料目录
OUTPUT_ROOT = BASE / "cycles"     # 批次输出根目录，新试验应使用独立目录
WINDOW_MIN = 30                   # 同化时刻前后各 30 分钟
MAX_DISTANCE_KM = 20.0            # 雷达格点匹配及检验配对的最大距离，单位 km
USE_CLOUD = True                  # 启用云雷达一维变分和水凝物增量写入
USE_MWR = True                    # 启用微波辐射计反演廓线
OUTPUT_CHECK = True               # 输出资料清单、增量及初值一致性检查
VERIFY_ANALYSIS = True            # 输出分析场与同期观测的拟合图及评分
PLOT_TIMES = "all"                # 选择绘图时次，默认覆盖全部同化时刻
```

`BASE` 为程序目录。修改路径时须保留变量的定义顺序。作业分区和进程数由 `PARTITION`、`TASKS` 指定。`MODEL_MODULES` 和 `MPI` 应与集群安装的 WRF、WRFDA 编译环境相匹配。

### 7.2　时间区间

单轮示例可设 `START_UTC = "2025030212"`、`END_UTC = "2025030218"`、`OUTPUT_ROOT = BASE / "cycles_demo"`。首轮须具有 12 UTC 的独立背景场及覆盖至 18 UTC 的边界。常规观测与云雷达资料按 12 UTC 匹配。完整批次默认保留 3 月 1 日四轮配置。

八位日期 `YYYYMMDD` 表示完整 UTC 日，结束日期包含当日 18 UTC 的同化。十位时间 `YYYYMMDDHH` 的小时仅允许 00、06、12、18。十位结束时间表示最后一次预报的终点，该时刻不再启动同化。

| START_UTC | END_UTC | 同化安排 | 预报终点 |
|---|---|---|---|
| `"20250301"` | `"20250301"` | 3 月 1 日 00、06、12、18 共 4 轮 | 3 月 2 日 00 |
| `"20250301"` | `"20250302"` | 包含首尾两天，共 8 轮 | 3 月 3 日 00 |
| `"2025030112"` | `"2025030118"` | 仅 12 时同化一次 | 当日 18 |
| `"2025030106"` | `"2025030218"` | 从 06 时开始连续 6 轮 | 次日 18 |

### 7.3　提交与监测

在安装目录执行 `python3 pipeline.py plan` 可核对时间序列。正式运行仅需执行以下命令。

```bash
python3 pipeline.py
```

在 Slurm 登录节点执行时，程序提交批处理作业。在已分配资源的作业环境中执行时，程序直接运行。每次提交处理指定时间区间，不注册长期定时任务。以下命令以默认批次为例。

```bash
squeue -u "$USER"
cat cycles/2025030100/status.json
tail -n 40 cycles/2025030100/slurm-*.log
```

`status.json` 中 `stage` 为 `complete` 表示主流程完成。应同时核查 `completed` 内各轮的 `cloud_update` 和 `verification_error`。变更输入或物理配置后须指定新的 `OUTPUT_ROOT`，避免复用既有结果。

## 8　结果检查与分析场拟合

| 参数及默认值 | 生成条件与目录 | 内容 |
|---|---|---|
| `OUTPUT_CHECK=True` | 初始场生成后，`verification/check/` | `report.html` 与 `field_changes.csv`，记录资料数量、雷达验收、场变量变化和初始场一致性 |
| `VERIFY_ANALYSIS=True` | 启用后，在本轮预报前生成 `verification/fit/` | 同化时刻背景与分析对同期观测的拟合程度 |
| `PLOT_TIMES="all"` | 仅筛选同化场拟合时次 | `"all"` 为全部，`"none"` 为关闭，`"ask"` 为提交前逐轮选择，`"2025030106,2025030112"` 为指定起报时刻 |

分析场拟合目录中的 `pairs.csv` 保存观测与模拟配对值，`scores.csv` 保存样本量及误差统计，`report.html` 汇总图表。偏差（Bias）定义为模拟值减观测值的平均值。均方根误差（RMSE）与平均绝对误差（MAE）均采用对应物理量的单位。同期拟合改善反映分析与观测的一致性，不能单独证明预报技巧提高。

每个同化时次、每种仪器的每个变量仅输出一张 PNG 散点图。图内英文标题标明仪器、变量、同化前后对比及 UTC 同化时刻。文件名格式为 `YYYYMMDDHHUTC_仪器代码_变量_Before_vs_After.png`。常规绘图与独立重绘采用相同的命名规则。

例如，2025 年 3 月 1 日 06 UTC 的云雷达拟合图 `verification/fit/2025030106UTC_RADAR_Ze_Before_vs_After.png` 使用同一组观测比较背景和一维分析的 PAMTRA 模拟反射率。颜色表示 2 × 2 dBZ 分箱内的样本数，采用共享对数色标。灰色虚线表示 1∶1 参考线，黑色实线表示普通最小二乘回归。样本不足或观测无变异时不绘制回归线。无有效雷达配对时不生成该图。

### 8.1　补充检验与重绘

保留原批次的起止时间、`OUTPUT_ROOT` 和 `USE_CLOUD`，启用分析场拟合并再次执行 `python3 pipeline.py`。各轮均存在 `COMPLETE.json` 时复用主预报，进度记录于 `reports_status.json`。不得同时提交相同输出批次。

已有配对数据时，可独立重绘指定时次的分析拟合图。

```bash
python3 pipeline.py redraw 2025030106
```

重绘读取 `verification/fit/pairs.csv`，缺少雷达配对时尝试读取已验收的分析廓线。输出位于该轮 `verification/fit/OLS_v3_<作业号>/`，以 `DONE.txt` 为完成标记。原目录中的图件可保留原修改时间。该操作不执行同化或预报。

### 8.2　异常排查

| 现象 | 诊断依据 |
|---|---|
| 未生成批次汇总 | 检查批次目录中的 Slurm 日志、安装目录中的 `error_*.log` 及计算节点实际使用的 Python 环境 |
| 常规同化中断 | 检查轮次目录中的 `obsproc.log` 和 `da.log`。质控前报告数与最终采用数应分别统计 |
| 边界更新或积分中断 | 检查 `bc.log`、`forecast/rsl.out.0000`、`forecast/rsl.error.0000` 和边界时间覆盖范围 |
| 某站缺少水凝物分析廓线 | 检查 `radar_stations.csv`、`radar_errors.csv`（如有）及一维变分摘要中的 `accepted`，区分时间窗、空间匹配、有效层数与验收条件 |
| 检验目录出现 `WAITING` 或报告异常 | 核查同化时刻的观测与有效配对，以及 `verification_*_error.txt`。报告异常可与主预报完成同时出现，旧图件不应作为本轮检验依据 |
