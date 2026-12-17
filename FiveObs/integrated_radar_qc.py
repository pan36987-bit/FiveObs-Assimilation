from __future__ import annotations

# 综合雷达数据读取与质量控制脚本
# 2026-12-08修订：标准BIN解码、真实距离坐标、完整高度显示和精确坐标导出
# 输出三套数据和图片：质控前、杂波标志质控后、极值剔除和高度一致性检查后

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 设置非交互式后端，避免GUI问题
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone
from dataclasses import dataclass
import re
import struct
from datetime import timedelta
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置区域 ====================
# 请在此处修改文件路径和相关参数

# 数据文件夹路径（请修改为实际路径）
# 一次处理一个站点、一个日期文件夹；换站点时改成对应的真实目录。
DATA_FOLDER = r"F:\Jiangsu Cloud Radar\云雷达基数据\云雷达基数据\58040_赣榆_34.856701N_119.127800E\20250302"

# 输出设置
OUTPUT_DIR = str(Path(__file__).resolve().parent / "integrated_qc_results_real_range")  # 新目录，避免覆盖旧高度结果
OUTPUT_IMAGE_PREFIX = "radar_reflectivity"  # 反射率图输出前缀
FIGURE_SIZE = (20, 8)  # 图像尺寸 (宽, 高)
FIGURE_DPI = 300  # 图像分辨率

# 数据处理参数
MAX_FILES = None  # 最大文件数量限制
# 高度由各 BIN 文件头自动读取，不再用最大高度或固定分辨率生成坐标。
# None 显示全部实际距离库；例如 (0, 10) 仅限制图片显示，不裁剪导出数据。
HEIGHT_DISPLAY_RANGE = None

# 时间过滤参数（可选，留空则自动获取）
START_TIME = None  # 开始时间，格式："20250301000000" 或 None
END_TIME = None    # 结束时间，格式："20250301235959" 或 None
AUTO_TIME_RANGE = True  # 是否自动从文件名获取时间范围

# 质控参数（数据筛选）
EXTREME_MIN_THRESHOLD = -40  # 极值最小阈值（dBZ），排除过低回波
EXTREME_MAX_THRESHOLD = 40   # 极值最大阈值（dBZ），排除异常强回波

# 高度一致性检查参数
HEIGHT_WINDOW_SIZE = 11      # 高度窗口大小，检查上下5个距离库（总共11个）
HEIGHT_THRESHOLD_RATIO = 0.5 # 高度阈值比例，50%阈值用于杂波识别

# ==================== 配置区域结束 ====================

MAGIC = 0x4D545352
MAGIC_BYTES = b"RSTM"

MOMENT_NAMES = {
    1: "Z1",
    2: "V1",
    3: "W1",
    4: "SNR1",
    6: "Zc1",
    17: "Z2",
    18: "V2",
    19: "W2",
    20: "SNR2",
    22: "Zc2",
    34: "LDR",
    43: "CF",
    47: "TYPE47_RESERVED",
    50: "IWC",
}


class RadarFormatError(RuntimeError):
    pass


@dataclass(frozen=True)
class StationMetadata:
    site_code: str
    site_name: str
    latitude_deg: float
    longitude_deg: float
    antenna_height_m: float
    ground_height_m: float
    radar_type: int
    manufacturer: str
    frequency_mhz: float
    wavelength_m: float
    horizontal_beam_width_deg: float
    vertical_beam_width_deg: float
    max_range_m: int
    distance_resolution_m: int
    polarization_type: int
    task_name: str
    task_description: str
    polarization_way: int
    scan_type: int
    cut_number: int


@dataclass
class RadarProfile:
    time_utc: datetime
    height_agl_m: np.ndarray
    ze_dbz: np.ndarray
    raw_code: np.ndarray
    station: StationMetadata
    source_path: Path
    segment_index: int
    radial_index: int
    radial_length_bytes: int
    moment_types: tuple[int, ...]
    moment_flags: dict[int, int]
    moment_data: dict[int, np.ndarray]
    ancillary_raw: dict[int, np.ndarray]
    filename_time_utc: datetime | None
    atmospheric_loss_db_per_km: float
    nyquist_speed_m_s: float
    misc_filter_mask: int
    start_range_m: int
    log_resolution_m: int
    doppler_resolution_m: int
    moment_headers: dict


def _decode_text(value: bytes) -> str:
    value = value.split(b"\0", 1)[0]
    for encoding in ("utf-8", "gb18030", "ascii"):
        try:
            return value.decode(encoding).strip()
        except UnicodeDecodeError as exc:
            # 部分站名字段的末尾截断了一个汉字；保留前面可解码的文字。
            
            
            
            if encoding == "utf-8" and exc.end == len(value) and exc.reason == "unexpected end of data":
                return value[:exc.start].decode("utf-8").strip()
            continue
    return value.decode("latin1", errors="replace").strip()


def _filename_time(path: Path) -> datetime | None:
    match = re.search(r"_(\d{14})_", path.name)
    if not match:
        return None
    try:return datetime.strptime(match.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:return None


def _station_metadata(data: bytes, base: int) -> tuple[StationMetadata, int, int, int, float, float, int]:
    if len(data) < base + 512:
        raise RadarFormatError("file is shorter than the 512-byte common header")
    magic, major, minor, generic_type = struct.unpack_from("<Ihhi", data, base)
    if magic != MAGIC:
        raise RadarFormatError(f"bad magic at byte {base}: 0x{magic:08X}")
    if generic_type != 1:
        raise RadarFormatError(f"generic_type={generic_type}; expected raw base data type 1")

    site = struct.unpack_from("<8s24sfffffhh6s10s", data, base + 32)
    radar = struct.unpack_from("<12fIHH96s", data, base + 104)
    task = struct.unpack_from("<16s96shh4iQi2f8f2f3f4B4H4B4I20s", data, base + 256)

    metadata = StationMetadata(
        site_code=_decode_text(site[0]),
        site_name=_decode_text(site[1]),
        latitude_deg=float(site[2]),
        longitude_deg=float(site[3]),
        antenna_height_m=float(site[4]),
        ground_height_m=float(site[5]),
        radar_type=int(site[8]),
        manufacturer=_decode_text(site[9]),
        frequency_mhz=float(radar[0]),
        wavelength_m=float(radar[1]),
        horizontal_beam_width_deg=float(radar[2]),
        vertical_beam_width_deg=float(radar[3]),
        max_range_m=int(radar[12]),
        distance_resolution_m=int(radar[13]),
        polarization_type=int(radar[14]),
        task_name=_decode_text(task[0]),
        task_description=_decode_text(task[1]),
        polarization_way=int(task[2]),
        scan_type=int(task[3]),
        cut_number=int(task[9]),
    )
    if metadata.cut_number != 1:
        raise RadarFormatError(f"本程序只处理单扫描配置的竖直廓线，cut_number={metadata.cut_number}")

    cut_offset = base + 512
    cut = struct.unpack_from("<hh4fhh6f4i2fI7f12s5I12sII4h92s", data, cut_offset)
    log_resolution_m = int(cut[14])
    doppler_resolution_m = int(cut[15])
    start_range_m = int(cut[16])
    atmospheric_loss_db_per_km = float(cut[18])
    nyquist_speed_m_s = float(cut[19])
    misc_filter_mask = int(cut[20])
    return (
        metadata,
        log_resolution_m,
        doppler_resolution_m,
        start_range_m,
        atmospheric_loss_db_per_km,
        nyquist_speed_m_s,
        misc_filter_mask,
    )


def _moment_values(data: bytes, data_offset: int, bin_bytes: int, bin_number: int,
                   data_length: int, scale: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    if bin_bytes not in (1, 2):
        raise RadarFormatError(f"unsupported bin_bytes={bin_bytes}")
    expected = bin_bytes * bin_number
    if expected > data_length:
        raise RadarFormatError(
            f"moment payload too short: bins need {expected} bytes but data_length={data_length}"
        )
    if data_offset + data_length > len(data):
        raise RadarFormatError("moment payload extends beyond file")
    dtype = np.dtype("u1") if bin_bytes == 1 else np.dtype("<u2")
    raw = np.frombuffer(data, dtype=dtype, count=bin_number, offset=data_offset).copy()
    values = np.full(bin_number, np.nan, dtype=np.float32)
    valid = raw > 1
    if scale == 0:
        raise RadarFormatError("moment scale is zero")
    values[valid] = (raw[valid].astype(np.float64) - float(offset)) / float(scale)
    return raw, values


def read_mm_bin(
    path: str | Path,
    ze_data_type: int = 1,
    ancillary_types: tuple[int, ...] | None = None,
) -> list[RadarProfile]:
    """读取一个标准毫米波 BIN 文件内的全部廓线，默认保留所有观测量。

    不去重、不平均、不裁剪高度、不筛选回波。反射率等连续观测量的
    原始编码 0/1 按格式解码为 NaN；原始整数仍保留。分类字段 CF 的
    0/1 类别照常保留。这里只检查文件结构，不进行气象质量控制。
    """
    source = Path(path)
    data = source.read_bytes()
    filename_time = _filename_time(source)
    profiles: list[RadarProfile] = []
    base = 0
    segment_index = 0

    while base < len(data):
        if len(data) - base < 512:
            raise RadarFormatError(f"{len(data)-base} trailing bytes after last complete record")
        (
            metadata,
            log_res,
            doppler_res,
            start_range,
            atmospheric_loss_db_per_km,
            nyquist_speed_m_s,
            misc_filter_mask,
        ) = _station_metadata(data, base)
        radial_offset = base + 512 + 256 * metadata.cut_number
        radial_index = 0
        parsed_radial = False

        while radial_offset < len(data):
            if data[radial_offset:radial_offset + 4] == MAGIC_BYTES:
                break
            if radial_offset + 64 > len(data):
                raise RadarFormatError("truncated radial header")
            radial = struct.unpack_from("<hhHHHHffQIIHH24s", data, radial_offset)
            moment_number = int(radial[4])
            epoch_seconds = int(radial[8])
            microseconds = int(radial[9])
            radial_length = int(radial[10])
            if moment_number < 1 or moment_number > 64:
                raise RadarFormatError(f"illegal moment_number={moment_number}")
            if radial_length < 64 or radial_offset + radial_length > len(data):
                raise RadarFormatError(f"illegal radial_length={radial_length}")

            moment_offset = radial_offset + 64
            decoded: dict[int, np.ndarray] = {}
            raw_codes: dict[int, np.ndarray] = {}
            flags_by_type: dict[int, int] = {}
            moment_types: list[int] = []
            bin_counts: dict[int, int] = {}
            moment_headers = {}
            for _ in range(moment_number):
                if moment_offset + 32 > radial_offset + radial_length:
                    raise RadarFormatError("truncated moment header")
                dtype, scale, value_offset, bin_bytes, bin_number, flags, data_length, _ = struct.unpack_from(
                    "<HHHHHhi16s", data, moment_offset
                )
                payload_offset = moment_offset + 32
                raw, values = _moment_values(
                    data, payload_offset, int(bin_bytes), int(bin_number), int(data_length), int(scale), int(value_offset)
                )
                dtype = int(dtype)
                # CF 是分类字段，0/1 也是合法类别，不能按连续量的缺测规则处理。
                # 保留仪器原始类别；本脚本不据此剔除任何距离库。
                
                
                
                if dtype == 43:
                    if int(scale) == 0:
                        raise RadarFormatError("CF moment scale is zero")
                    values = (
                        raw.astype(np.float64) - float(value_offset)
                    ) / float(scale)
                    values = values.astype(np.float32)
                moment_types.append(dtype)
                flags_by_type[dtype] = int(flags)
                bin_counts[dtype] = int(bin_number)
                moment_headers[dtype] = dict(
                    scale=int(scale), offset=int(value_offset),
                    bytes_per_gate=int(bin_bytes), gate_count=int(bin_number),
                    flags=int(flags), data_length_bytes=int(data_length),
                )
                if dtype == ze_data_type or ancillary_types is None or dtype in ancillary_types:
                    decoded[dtype] = values
                    raw_codes[dtype] = raw
                moment_offset += 32 + int(data_length)

            if moment_offset != radial_offset + radial_length:
                raise RadarFormatError(
                    f"radial length mismatch: decoded to {moment_offset}, declared end {radial_offset+radial_length}"
                )
            if ze_data_type not in decoded:
                available = ", ".join(f"{x}:{MOMENT_NAMES.get(x, 'UNKNOWN')}" for x in moment_types)
                raise RadarFormatError(f"Ze data type {ze_data_type} absent; available moments: {available}")

            ze = decoded[ze_data_type]
            ze_raw = raw_codes[ze_data_type]
            resolution = log_res if log_res > 0 else metadata.distance_resolution_m
            if resolution <= 0:
                raise RadarFormatError("no positive range resolution in cut or radar header")
            height = start_range + np.arange(ze.size, dtype=np.float64) * float(resolution)
            if not np.all(np.isfinite(height)) or np.any(height < 0) or np.any(np.diff(height) <= 0):
                raise RadarFormatError("illegal or non-increasing height coordinate")
            if metadata.scan_type != 7:
                raise RadarFormatError(
                    f"scan_type={metadata.scan_type}; this reader's height output requires vertical THI scan type 7"
                )
            try:
                time_utc = datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).replace(microsecond=microseconds)
            except (OverflowError, OSError, ValueError) as exc:
                raise RadarFormatError(f"illegal profile epoch {epoch_seconds}+{microseconds} us") from exc

            profiles.append(RadarProfile(
                time_utc=time_utc,
                height_agl_m=height,
                ze_dbz=ze,
                raw_code=ze_raw,
                station=metadata,
                source_path=source,
                segment_index=segment_index,
                radial_index=radial_index,
                radial_length_bytes=radial_length,
                moment_types=tuple(moment_types),
                moment_flags=flags_by_type,
                moment_data={key: decoded[key] for key in decoded if key != ze_data_type},
                ancillary_raw={key: raw_codes[key] for key in raw_codes if key != ze_data_type},
                filename_time_utc=filename_time,
                atmospheric_loss_db_per_km=atmospheric_loss_db_per_km,
                nyquist_speed_m_s=nyquist_speed_m_s,
                misc_filter_mask=misc_filter_mask,
                start_range_m=start_range,
                log_resolution_m=log_res,
                doppler_resolution_m=doppler_res,
                moment_headers=moment_headers,
            ))
            parsed_radial = True
            radial_offset += radial_length
            radial_index += 1
            if radial_offset == len(data) or data[radial_offset:radial_offset + 4] == MAGIC_BYTES:
                break

        if not parsed_radial:
            raise RadarFormatError(f"record at byte {base} contains no radial")
        base = radial_offset
        segment_index += 1

    return profiles



class IntegratedRadarQC:
    """综合雷达数据读取与质量控制器
    
    集成了数据读取、杂波质控、极值剔除、高度一致性检查等功能
    输出三套完整的数据和可视化结果
    """
    
    def __init__(self):
        """初始化综合质控器"""
        # 原始文件按公共头、扫描头、径向头和观测量头逐段解码。
        # 数据存储
        self.original_data = None  # 原始解码反射率；编码0/1为NaN，不用-51冒充有效值
        self.clutter_filtered_data = None  # 杂波质控后数据
        self.final_qc_data = None  # 最终质控后数据
        
        # 元数据
        self.time_info = []
        self.height_levels = None  # 千米，竖直观测时相对雷达天线的距离
        self.range_from_antenna_m = None
        self.station_metadata = None
        self.profile_geometry = []
        self._last_profile = None
        self.clutter_flags_all = []
        self.valid_masks_all = []
        
        # 质控掩码
        self.extreme_values_mask = None
        self.height_consistency_mask = None
        self.final_qc_mask = None
        
        # 数据保留率统计
        self.retention_stats = {}
        
    def extract_time_from_filename(self, filename):
        """从文件名中提取时间信息
        
        支持格式：Z_RADA_I_58040_20250301000000_O_YCCR_YLU3_RAW_MM
        
        Args:
            filename (str): 文件名
            
        Returns:
            str: 提取的时间字符串 (YYYYMMDDHHMMSS) 或 None
        """
        try:
            # 按下划线分割文件名
            parts = filename.split('_')
            
            # 查找时间字段（14位数字：YYYYMMDDHHMMSS）
            for part in parts:
                if len(part) == 14 and part.isdigit():
                    # 验证时间格式的合理性
                    year = int(part[:4])
                    month = int(part[4:6])
                    day = int(part[6:8])
                    hour = int(part[8:10])
                    minute = int(part[10:12])
                    second = int(part[12:14])
                    
                    # 基本范围检查
                    if (2000 <= year <= 2100 and 1 <= month <= 12 and 
                        1 <= day <= 31 and 0 <= hour <= 23 and 
                        0 <= minute <= 59 and 0 <= second <= 59):
                        return part
            
            return None
            
        except (ValueError, IndexError):
            return None
    
    def format_time_label(self, time_str):
        """格式化时间标签用于显示
        
        Args:
            time_str (str): 时间字符串 (YYYYMMDDHHMMSS)
            
        Returns:
            str: 格式化的时间标签
        """
        try:
            if len(time_str) == 14:
                year = time_str[:4]
                month = time_str[4:6]
                day = time_str[6:8]
                hour = time_str[8:10]
                minute = time_str[10:12]
                return f"{year}-{month}-{day} {hour}:{minute}"
            return time_str
        except:
            return time_str
    
    def _get_clutter_flag_name(self, flag):
        """获取杂波质控码的含义
        
        Args:
            flag (int): 杂波质控码
            
        Returns:
            str: 质控码含义
        """
        flag_names = {
            0: "气象回波",
            1: "晴空回波", 
            2: "距离副瓣回波",
            3: "速度模糊回波",
            4: "距离模糊回波",
            5: "杂波回波",
            6: "异常回波",
            7: "噪声回波"
        }
        return flag_names.get(flag, f"未知质控码({flag})")
    
    def _profile_result(self, profile):
        """把解码结果接到原有质控接口，不截短距离库。"""
        original = np.asarray(profile.ze_dbz, dtype=np.float64).copy()
        flags = profile.moment_data.get(43)
        if flags is not None:
            if flags.shape != original.shape:
                raise RadarFormatError("CF 与反射率距离库数量不一致，不能按序号截短配对")
            flags = np.asarray(flags).copy()
            valid = np.isfinite(original) & np.isfinite(flags) & (flags == 0)
        else:
            valid = np.isfinite(original)
            print("  未提供 CF：保留解码有效值，由后续极值和高度一致性质控处理")
        filtered = np.where(valid, original, np.nan)
        self._last_profile = profile
        return original, filtered, profile.time_utc.strftime('%Y%m%d%H%M%S'), flags, valid

    def read_single_file(self, file_path):
        """兼容原来的五项返回值；一文件多廓线请用 read_multiple_files。"""
        try:
            profiles = read_mm_bin(file_path)
            if len(profiles) != 1:
                raise RadarFormatError("文件包含多条廓线，请使用批量接口，避免只取第一条")
            result = self._profile_result(profiles[0])
            self.station_metadata = profiles[0].station
            self.range_from_antenna_m = profiles[0].height_agl_m.copy()
            self.height_levels = self.range_from_antenna_m / 1000.0
            return result
        except Exception as exc:
            print(f"读取文件失败 {file_path}: {exc}")
            return None, None, None, None, None

    def read_multiple_files(self, folder_path, file_pattern="Z_RADA_I_*",
                            time_filter=None, max_files=None):
        """按真实距离合并同一站点的廓线；未观测的距离位置填 NaN，不插值。"""
        try:
            folder = Path(folder_path)
            files = sorted(p for p in folder.glob(file_pattern)
                           if p.is_file() and p.suffix.lower() == '.bin')
            if time_filter:
                start = time_filter.get('start') or '00000000000000'
                end = time_filter.get('end') or '99999999999999'
                files = [p for p in files if (self.extract_time_from_filename(p.name) is not None
                         and start <= self.extract_time_from_filename(p.name) <= end)]
            if max_files is not None:
                if max_files < 1:
                    raise ValueError("max_files 必须为正整数或 None")
                if len(files) > max_files:
                    indices = np.linspace(0, len(files)-1, max_files, dtype=int)
                    files = [files[i] for i in indices]
            if not files:
                raise FileNotFoundError(f"未找到所选 BIN 文件：{folder}")
            print(f"找到 {len(files)} 个 BIN 文件")
            profiles = []
            for i, path in enumerate(files, 1):
                # 保存文件内全部径向和拼接记录，不静默丢弃后续廓线。
                profiles.extend(read_mm_bin(path))
                if i == 1 or i % 100 == 0 or i == len(files):
                    print(f"读取进度：{i}/{len(files)}")
            profiles.sort(key=lambda p: (p.time_utc, str(p.source_path), p.segment_index, p.radial_index))
            sites = {p.station.site_code for p in profiles}
            if len(sites) != 1:
                raise ValueError(f"同一时高矩阵不能混合站点 {sorted(sites)}；请按站点分别运行")
            # 同站不同文件的库数可以不同，只取真实距离坐标的并集。
            # 不把门序号当高度，不截短，也不把短廓线拉伸到长廓线的范围。
            ranges = np.unique(np.concatenate([p.height_agl_m for p in profiles]))
            self.range_from_antenna_m = ranges
            self.height_levels = ranges / 1000.0
            self.station_metadata = profiles[0].station
            shape = (len(ranges), len(profiles))
            original = np.full(shape, np.nan, dtype=np.float64)
            filtered = np.full(shape, np.nan, dtype=np.float64)
            clutter_all, valid_all, geometry = [], [], []
            times = []
            for t, p in enumerate(profiles):
                raw, clean, time, flags, valid = self._profile_result(p)
                index = np.searchsorted(ranges, p.height_agl_m)
                if not np.array_equal(ranges[index], p.height_agl_m):
                    raise ValueError("真实距离坐标映射失败")
                original[index, t] = raw
                filtered[index, t] = clean
                flag_column = np.full(len(ranges), np.nan)
                valid_column = np.zeros(len(ranges), dtype=bool)
                if flags is not None:
                    flag_column[index] = flags
                valid_column[index] = valid
                clutter_all.append(flag_column)
                valid_all.append(valid_column)
                times.append(time)
                spacing = p.log_resolution_m if p.log_resolution_m > 0 else p.station.distance_resolution_m
                geometry.append(dict(
                    Time_UTC=time, Station=p.station.site_code, Source_File=str(p.source_path),
                    Start_Range_m=p.start_range_m, Resolution_m=spacing,
                    Gate_Count=len(p.ze_dbz), Last_Range_m=float(p.height_agl_m[-1]),
                    Antenna_Header_Height_m=p.station.antenna_height_m,
                    Ground_Header_Height_m=p.station.ground_height_m,
                    Segment=p.segment_index, Radial=p.radial_index,
                ))
            self.original_data, self.clutter_filtered_data = original, filtered
            self.final_qc_data = None
            self.time_info, self.profile_geometry = times, geometry
            self.clutter_flags_all, self.valid_masks_all = clutter_all, valid_all
            baseline = int(np.isfinite(original).sum())
            retained = int(np.isfinite(filtered).sum())
            self.retention_stats = dict(baseline_count=baseline, clutter_filtered_count=retained,
                                       clutter_retention_rate=100.0*retained/baseline if baseline else 0.0)
            print(f"数据矩阵：{shape}（真实距离×UTC时次），站点 {next(iter(sites))}")
            self.set_height_levels()
            return True
        except Exception as exc:
            print(f"批量读取失败：{exc}")
            return False

    def set_height_levels(self, max_height_km=None, resolution_m=None):
        """使用文件头生成的实际距离；旧参数仅兼容旧调用，不改变坐标。"""
        if self.original_data is None or self.range_from_antenna_m is None:
            raise ValueError("请先读取包含距离参数的 BIN 文件，不能凭数组长度猜测高度")
        if len(self.range_from_antenna_m) != self.original_data.shape[0]:
            raise ValueError("距离坐标与数据行数不一致")
        if max_height_km is not None or resolution_m is not None:
            print("忽略旧的最大高度/固定分辨率参数，使用 BIN 文件头的真实距离")
        self.height_levels = self.range_from_antenna_m / 1000.0
        print(f"距天线高度：{self.height_levels[0]:.3f}—{self.height_levels[-1]:.3f} km，"
              f"{len(self.height_levels)} 个真实距离位置；未裁剪到10公里")

    def _plot_height_mask(self, data):
        """图片范围独立于数据坐标；默认显示全部距离库。"""
        if self.height_levels is None or len(self.height_levels) != data.shape[0]:
            raise ValueError("缺少真实距离坐标，不能用默认30米或0—10公里代替")
        mask = np.ones(len(self.height_levels), dtype=bool)
        if HEIGHT_DISPLAY_RANGE is not None:
            low, high = HEIGHT_DISPLAY_RANGE
            if low >= high:
                raise ValueError("HEIGHT_DISPLAY_RANGE 必须为递增区间")
            mask &= (self.height_levels >= low) & (self.height_levels <= high)
        if not np.any(mask):
            raise ValueError("显示范围内没有实际距离库")
        return mask

    def _draw_height_mesh(self, ax, data, heights, cmap, v_lim):
        """按距离库边界和 UTC 实际时间绘图，长间隔保留空白。"""
        if len(heights) > 1:
            edges = np.r_[heights[0]-(heights[1]-heights[0])/2,
                          (heights[:-1]+heights[1:])/2,
                          heights[-1]+(heights[-1]-heights[-2])/2]
        else:
            spacing = self.profile_geometry[0]['Resolution_m']/1000.0
            edges = np.array([heights[0]-spacing/2, heights[0]+spacing/2])
        edges[0] = max(0.0, edges[0])
        times = mdates.date2num([datetime.strptime(value, '%Y%m%d%H%M%S')
                                 for value in self.time_info])
        times, first_indices = np.unique(times, return_index=True)
        gaps = np.diff(times)
        # 同秒重复廓线仍保留在数据里，图上显示第一个。单时次的色块宽一分钟。
        half_width = np.median(gaps)/2 if len(gaps) else 30/86400
        half_gaps = np.minimum(gaps/2, half_width)
        left = times - np.r_[half_width, half_gaps]
        right = times + np.r_[half_gaps, half_width]
        time_edges = np.unique(np.r_[left, right])
        columns = np.searchsorted(time_edges, left)
        display = np.full((len(heights), len(time_edges)-1), np.nan)
        display[:, columns] = data[:, first_indices]
        mesh = ax.pcolormesh(time_edges, edges,
                             np.ma.masked_invalid(display), cmap=cmap,
                             vmin=v_lim[0], vmax=v_lim[1], shading='flat')
        limits = HEIGHT_DISPLAY_RANGE if HEIGHT_DISPLAY_RANGE is not None else (edges[0], edges[-1])
        ax.set_ylim(*limits)
        ax.set_xlim(time_edges[0], time_edges[-1])
        locator = mdates.AutoDateLocator(tz=timezone.utc, minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=timezone.utc))
        return mesh

    def remove_extreme_values(self, Z, min_threshold=-40, max_threshold=40):
        """去除极值和特殊无效值
        
        Args:
            Z (np.ndarray): 反射率数据
            min_threshold (float): 最小阈值
            max_threshold (float): 最大阈值
            
        Returns:
            np.ndarray: 极值掩码
        """
        # 缺测已经按原始编码解码为 NaN；这里只按设置的阈值筛选
        return np.isfinite(Z) & (Z >= min_threshold) & (Z <= max_threshold)
    
    def height_consistency_check(self, Z, window_size=11, threshold_ratio=0.5):
        """高度一致性检查，去除散乱杂波
        
        Args:
            Z (np.ndarray): 反射率数据
            window_size (int): 高度窗口大小
            threshold_ratio (float): 阈值比例
            
        Returns:
            np.ndarray: 高度一致性掩码
        """
        mask = np.ones_like(Z, dtype=bool)
        
        for t in range(Z.shape[1]):  # 数据是(高度×时间)
            profile = Z[:, t]
            
            for h in range(Z.shape[0]):
                # 如果当前点没有回波，直接标记为False
                if np.isnan(profile[h]) or profile[h] < EXTREME_MIN_THRESHOLD:
                    mask[h, t] = False
                    continue
                
                # 检查上下5个距离库（总共11个距离库）
                start_idx = max(0, h - 5)
                end_idx = min(Z.shape[0], h + 6)
                
                window_data = profile[start_idx:end_idx]
                # 统计有回波的距离库个数
                valid_echoes = np.sum((~np.isnan(window_data)) & (window_data >= EXTREME_MIN_THRESHOLD))
                total_points = len(window_data)
                
                # 如果有回波的距离库个数小于总数的50%，则认为是零散杂波
                if valid_echoes / total_points < threshold_ratio:
                    mask[h, t] = False
        
        return mask
    
    def apply_advanced_quality_control(self):
        """应用高级质量控制（极值剔除+高度一致性检查）
        
        Returns:
            bool: 是否成功应用质控
        """
        if self.clutter_filtered_data is None:
            print("请先读取数据")
            return False
        
        try:
            print("\n开始应用高级质量控制...")
            Z = self.clutter_filtered_data.copy()
            
            # 获取基准数据量（剔除-51dbz后的数据量）
            baseline_valid = self.retention_stats.get('baseline_count', 0)
            
            # 步骤2: 去除极值
            print("\n=== 质控步骤2: 极值剔除 ===")
            self.extreme_values_mask = self.remove_extreme_values(
                Z, min_threshold=EXTREME_MIN_THRESHOLD, max_threshold=EXTREME_MAX_THRESHOLD)
            print(f"使用极值阈值: {EXTREME_MIN_THRESHOLD} 到 {EXTREME_MAX_THRESHOLD} dBZ")
            
            # 应用极值掩码并统计
            extreme_filtered_data = Z.copy()
            extreme_filtered_data[~self.extreme_values_mask] = np.nan
            extreme_valid = np.sum(~np.isnan(extreme_filtered_data))
            
            if baseline_valid > 0:
                extreme_retention_rate = (extreme_valid / baseline_valid) * 100
                clutter_valid = np.sum(~np.isnan(Z))
                print(f"极值剔除前数据量: {clutter_valid:,} 个数据点")
                print(f"极值剔除后数据量: {extreme_valid:,} 个数据点")
                print(f"极值剔除数据保留率（基于基准数据量）: {extreme_retention_rate:.2f}%")
                
                # 保存统计数据
                self.retention_stats['extreme_filtered_count'] = extreme_valid
                self.retention_stats['extreme_retention_rate'] = extreme_retention_rate
            else:
                print(f"警告: 基准数据量为0，无法计算保留率")
            
            # 步骤3: 高度一致性检查
            print("\n=== 质控步骤3: 高度一致性检查 ===")
            self.height_consistency_mask = self.height_consistency_check(
                Z, window_size=HEIGHT_WINDOW_SIZE, threshold_ratio=HEIGHT_THRESHOLD_RATIO)
            print(f"使用参数: 窗口大小={HEIGHT_WINDOW_SIZE}, 阈值比例={HEIGHT_THRESHOLD_RATIO}")
            
            # 合并掩码
            self.final_qc_mask = self.extreme_values_mask & self.height_consistency_mask
            
            # 应用最终掩码
            self.final_qc_data = Z.copy()
            self.final_qc_data[~self.final_qc_mask] = np.nan
            
            # 统计高度一致性检查的结果
            final_valid = np.sum(~np.isnan(self.final_qc_data))
            
            if baseline_valid > 0:
                height_retention_rate = (final_valid / baseline_valid) * 100
                print(f"高度一致性检查前数据量: {extreme_valid:,} 个数据点")
                print(f"高度一致性检查后数据量: {final_valid:,} 个数据点")
                print(f"高度一致性检查数据保留率（基于基准数据量）: {height_retention_rate:.2f}%")
                
                # 保存统计数据
                self.retention_stats['height_filtered_count'] = final_valid
                self.retention_stats['height_retention_rate'] = height_retention_rate
            else:
                print(f"警告: 基准数据量为0，无法计算保留率")
            
            # 统计总体结果
            if baseline_valid > 0:
                total_retention_rate = (final_valid / baseline_valid) * 100
                print(f"\n=== 总体质控结果 ===")
                print(f"基准数据量（剔除-51dbz后）: {baseline_valid:,} 个数据点")
                print(f"最终质控后数据量: {final_valid:,} 个数据点")
                print(f"总体数据保留率（基于基准数据量）: {total_retention_rate:.2f}%")
                
                # 保存总体统计数据
                self.retention_stats['final_count'] = final_valid
                self.retention_stats['total_retention_rate'] = total_retention_rate
            
            print(f"\n高级质控完成！")
            return True
            
        except Exception as e:
            print(f"高级质控失败: {e}")
            return False
    
    def export_excel_data(self, output_dir, stage_name, data, suffix=""):
        """导出Excel数据
        
        Args:
            output_dir (str): 输出目录
            stage_name (str): 阶段名称
            data (np.ndarray): 数据
            suffix (str): 文件名后缀
            
        Returns:
            str: 输出文件路径
        """
        try:
            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)
            
            # 准备列名（时间标签）- 使用YYYYMMDDHHMMSS格式
            columns = [str(time_str) for time_str in self.time_info]
            
            # 准备行索引（高度标签）
            if self.height_levels is not None:
                index = [f'{height:.3f}' for height in self.height_levels]  # 仍为千米文本，保留米级精度
            else:
                index = [f"Level_{i}" for i in range(data.shape[0])]
            
            # 创建DataFrame
            df = pd.DataFrame(data, index=index, columns=columns)
            df.index.name = 'Height(km)'
            
            # 输出文件路径
            output_path = os.path.join(output_dir, f"radar_data_{stage_name}{suffix}.xlsx")
            
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Reflectivity data sheet
                df.to_excel(writer, sheet_name='reflectivity_data', index=True)
                
                # Data information sheet
                info_data = {
                    'Parameter': ['File Count', 'Height Levels', 'Time Points', 'Data Range', 'Valid Data Points'],
                    'Value': [
                        len(self.time_info),
                        data.shape[0],
                        data.shape[1],
                        f"{np.nanmin(data):.2f} ~ {np.nanmax(data):.2f} dBZ",
                        np.sum(~np.isnan(data))
                    ]
                }
                df_info = pd.DataFrame(info_data)
                df_info.to_excel(writer, sheet_name='data_info', index=False)
                
                # Height information sheet
                if self.height_levels is not None:
                    height_info = pd.DataFrame({
                        'Height(km)': self.height_levels,
                        'Height_Index': range(len(self.height_levels))
                    })
                    height_info.to_excel(writer, sheet_name='height_info', index=False)
                
                # Time information sheet
                time_info_data = {
                    'Original_Time': self.time_info,
                    'Formatted_Time': columns
                }
                df_time = pd.DataFrame(time_info_data)
                df_time.to_excel(writer, sheet_name='time_info', index=False)
            
            print(f"Excel文件已保存: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"导出Excel失败: {e}")
            return None
    
    def plot_radar_data(self, output_dir, stage_name, data, title, suffix=""):
        """绘制雷达反射率图
        
        Args:
            output_dir (str): 输出目录
            stage_name (str): 阶段名称
            data (np.ndarray): 数据
            title (str): 图片标题
            suffix (str): 文件名后缀
            
        Returns:
            str: 输出文件路径
        """
        try:
            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)
            
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 创建图形
            fig, ax = plt.subplots(figsize=FIGURE_SIZE)
            
            # 数据预处理
            plot_data = data.copy()
            
            # 只控制显示范围，不更改真实坐标或导出数据。
            height_mask = self._plot_height_mask(plot_data)
            plot_data = plot_data[height_mask, :]
            plot_heights = self.height_levels[height_mask]

            # 设置绘图参数
            v_lim = (-40, 40)
            cmap = plt.cm.jet
            cmap.set_under('white')
            
            # 绘制图像
            mesh = self._draw_height_mesh(ax, plot_data, plot_heights, cmap, v_lim)

            ax.set_ylabel('距天线高度 (km)', fontsize=12, fontweight='bold')
            ax.set_xlabel('时间 (UTC)', fontsize=12, fontweight='bold')
            ax.set_title(f'{self.station_metadata.site_code}  {title}', fontsize=14, fontweight='bold')
            ax.grid(False)
            
            # 添加颜色条
            cbar = plt.colorbar(mesh, ax=ax, shrink=0.8)
            cbar.set_label('反射率 (dBZ)', fontsize=10)
            
            plt.tight_layout()
            
            # 保存图片
            output_path = os.path.join(output_dir, f"radar_plot_{stage_name}{suffix}.png")
            plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close()
            
            print(f"反射率图已保存: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"绘制反射率图失败: {e}")
            plt.close()
            return None
    
    def run_complete_analysis(self, data_folder):
        """运行完整的分析流程
        
        Args:
            data_folder (str): 数据文件夹路径
            
        Returns:
            bool: 是否成功完成分析
        """
        try:
            print("=" * 60)
            print("开始综合雷达数据质量控制分析")
            print("=" * 60)
            
            # 步骤1: 读取数据
            print("\n步骤1: 读取雷达数据文件")
            time_filter = None
            if START_TIME and END_TIME:
                time_filter = {'start': START_TIME, 'end': END_TIME}
            
            success = self.read_multiple_files(
                data_folder, 
                time_filter=time_filter, 
                max_files=MAX_FILES
            )
            
            if not success:
                print("数据读取失败")
                return False
            
            # 设置高度层
            self.set_height_levels()
            
            # 步骤2: 应用高级质量控制
            print("\n步骤2: 应用高级质量控制")
            success = self.apply_advanced_quality_control()
            
            if not success:
                print("质量控制失败")
                return False
            
            # 步骤3: 仅导出最终质控数据和图片
            print("\n步骤3: 导出最终质控结果")
            
            # 最终质控后数据
            print("\n导出最终质控后数据")
            excel = self.export_excel_data(OUTPUT_DIR, "03_final_qc", self.final_qc_data)
            if not excel:
                return False
            picture = self.plot_radar_data(OUTPUT_DIR, "03_final_qc", self.final_qc_data, "质控后反射率")
            if not picture:
                return False
            
            print("\n" + "=" * 60)
            print("综合分析完成！")
            print(f"结果保存在: {OUTPUT_DIR}")
            print("=" * 60)
            
            return True
            
        except Exception as e:
            print(f"综合分析失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def plot_retention_pie_chart(self):
        """绘制数据保留率饼图"""
        try:
            if not self.retention_stats:
                print("没有数据保留率统计信息，跳过饼图绘制")
                return
            
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 创建图形
            fig, ax = plt.subplots(figsize=(12, 10))
            fig.suptitle('雷达数据质量控制保留率统计', fontsize=16, fontweight='bold', y=0.95)
            
            # 获取统计数据
            baseline_count = self.retention_stats.get('baseline_count', 0)
            clutter_count = self.retention_stats.get('clutter_filtered_count', 0)
            extreme_count = self.retention_stats.get('extreme_filtered_count', 0)
            final_count = self.retention_stats.get('final_count', 0)
            
            if baseline_count == 0:
                print("基准数据量为0，无法绘制饼图")
                plt.close()
                return
            
            # 获取各步骤保留率（都基于基准数据量）
            clutter_rate = self.retention_stats.get('clutter_retention_rate', 0)
            extreme_rate = self.retention_stats.get('extreme_retention_rate', 0)
            height_rate = self.retention_stats.get('height_retention_rate', 0)
            total_rate = self.retention_stats.get('total_retention_rate', 0)
            
            # 计算各步骤的损失率（都基于基准数据量）
            clutter_loss = 100 - clutter_rate  # 杂波过滤损失
            extreme_loss = clutter_rate - extreme_rate if extreme_rate > 0 else 0  # 极值剔除损失
            height_loss = extreme_rate - height_rate if height_rate > 0 else 0  # 高度检查损失
            
            labels = ['最终保留', '杂波过滤损失', '极值剔除损失', '高度检查损失']
            sizes = [total_rate, clutter_loss, extreme_loss, height_loss]
            colors = ['#2E8B57', '#FF6B6B', '#4ECDC4', '#45B7D1']
            
            # 过滤掉为0的数据
            filtered_labels = []
            filtered_sizes = []
            filtered_colors = []
            for i, size in enumerate(sizes):
                if size > 0:
                    filtered_labels.append(labels[i])
                    filtered_sizes.append(size)
                    filtered_colors.append(colors[i])
            
            if filtered_sizes:
                # 绘制饼图，不显示百分比在饼图上
                wedges, texts = ax.pie(filtered_sizes, 
                                      labels=None,  # 不显示标签在饼图上
                                      colors=filtered_colors, 
                                      startangle=90, 
                                      explode=[0.08]*len(filtered_sizes))
                
                ax.set_title('数据保留率分布', fontsize=14, fontweight='bold', pad=20)
                
                # 添加带延长线的标签和百分比
                bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8)
                kw = dict(arrowprops=dict(arrowstyle="-", color="black", lw=1.5),
                         bbox=bbox_props, zorder=0, va="center")
                
                for i, (wedge, label, size) in enumerate(zip(wedges, filtered_labels, filtered_sizes)):
                    ang = (wedge.theta2 - wedge.theta1)/2. + wedge.theta1
                    y = np.sin(np.deg2rad(ang))
                    x = np.cos(np.deg2rad(ang))
                    
                    # 设置标签位置
                    horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
                    connectionstyle = "angle,angleA=0,angleB={}".format(ang)
                    kw["arrowprops"].update({"connectionstyle": connectionstyle})
                    
                    # 添加标签和百分比
                    label_text = f"{label}\n{size:.1f}%"
                    ax.annotate(label_text, xy=(x, y), xytext=(1.35*np.sign(x), 1.4*y),
                               horizontalalignment=horizontalalignment, fontsize=11, fontweight='bold', **kw)
            
            # 添加详细统计信息
            stats_text = f"""详细统计信息：
• 基准数据量（剔除-51dbz后）: {baseline_count:,} 个数据点
• 杂波过滤后: {clutter_count:,} 个数据点 ({clutter_rate:.1f}%)
• 极值剔除后: {extreme_count:,} 个数据点 ({extreme_rate:.1f}%)
• 最终保留: {final_count:,} 个数据点 ({total_rate:.1f}%)

注：所有保留率均基于基准数据量计算

质控步骤损失率：
• 杂波过滤损失: {clutter_loss:.1f}%
• 极值剔除损失: {extreme_loss:.1f}%
• 高度检查损失: {height_loss:.1f}%"""
            
            # 将统计信息放在右侧
            fig.text(0.02, 0.5, stats_text, fontsize=10, 
                    bbox=dict(boxstyle="round,pad=0.8", facecolor="lightgray", alpha=0.9),
                    verticalalignment='center')
            
            # 调整布局，为左侧文本留出空间
            plt.subplots_adjust(left=0.35, right=0.95, top=0.9, bottom=0.1)
            
            # 保存图片
            output_path = os.path.join(OUTPUT_DIR, "data_retention_pie_chart.png")
            plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close()
            
            print(f"数据保留率饼图已保存: {output_path}")
            
        except Exception as e:
            print(f"绘制数据保留率饼图失败: {e}")
            plt.close()
    
    def plot_comprehensive_comparison(self):
        """绘制综合对比图"""
        try:
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
            plt.rcParams['axes.unicode_minus'] = False
            
            fig, axes = plt.subplots(3, 1, figsize=(20, 12))
            fig.suptitle('毫米波测云雷达质量控制综合对比', fontsize=16, fontweight='bold')
            
            # 设置绘图参数
            v_lim = (-40, 40)
            cmap = plt.cm.jet
            cmap.set_under('white')
            
            height_mask = self._plot_height_mask(self.original_data)
            plot_heights = self.height_levels[height_mask]
            original_subset = self.original_data[height_mask, :]
            clutter_subset = self.clutter_filtered_data[height_mask, :]
            final_subset = self.final_qc_data[height_mask, :]

            
            # 1. 质控前数据
            ax1 = axes[0]
            mesh1 = self._draw_height_mesh(ax1, original_subset, plot_heights, cmap, v_lim)
            ax1.set_title('质控前反射率数据（完全原始数据）', fontsize=12, fontweight='bold')
            ax1.set_ylabel('距天线高度 (km)', fontsize=10)
            ax1.grid(True, alpha=0.3)
            
            # 2. 杂波标志质控后数据
            ax2 = axes[1]
            mesh2 = self._draw_height_mesh(ax2, clutter_subset, plot_heights, cmap, v_lim)
            ax2.set_title('杂波标志质控后反射率数据', fontsize=12, fontweight='bold')
            ax2.set_ylabel('距天线高度 (km)', fontsize=10)
            ax2.grid(True, alpha=0.3)
            
            # 3. 最终质控后数据
            ax3 = axes[2]
            mesh3 = self._draw_height_mesh(ax3, final_subset, plot_heights, cmap, v_lim)
            ax3.set_title('极值剔除和高度一致性检查后反射率数据', fontsize=12, fontweight='bold')
            ax3.set_ylabel('距天线高度 (km)', fontsize=10)
            ax3.set_xlabel('时间 (UTC)', fontsize=10)
            ax3.grid(True, alpha=0.3)
            
            # 添加颜色条
            cbar = fig.colorbar(mesh3, ax=axes, shrink=0.6, aspect=30)
            cbar.set_label('反射率 (dBZ)', fontsize=10)
            
            plt.tight_layout()
            
            # 保存图片
            output_path = os.path.join(OUTPUT_DIR, "comprehensive_comparison.png")
            plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close()
            
            print(f"综合对比图已保存: {output_path}")
            
        except Exception as e:
            print(f"绘制综合对比图失败: {e}")
            plt.close()

def main():
    """主函数"""
    # 创建综合质控器
    qc = IntegratedRadarQC()
    
    # 运行完整分析
    success = qc.run_complete_analysis(DATA_FOLDER)
    
    if success:
        print("\n分析成功完成！")
        print(f"请查看输出目录: {OUTPUT_DIR}")
        print("\n输出文件包括:")
        print("1. radar_data_03_final_qc.xlsx - 最终质控后数据")
        print("2. radar_plot_03_final_qc.png - 最终质控后反射率图")
    else:
        print("\n分析失败，请检查配置和数据文件")

if __name__ == "__main__":
    main()
