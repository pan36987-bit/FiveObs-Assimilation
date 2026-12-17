"""FiveObs V1.0 · 五源循环同化预报。正式运行 python3 pipeline.py，查看计划 python3 pipeline.py plan。"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime,timedelta,timezone
import sys,os,re,subprocess,shutil,contextlib,ctypes,warnings,math,csv,json
BASE=Path(__file__).resolve().parent
HOME=Path.home()

# ==================== 用户总控区 · 全部时间使用 UTC ====================
# 1. 只填起止时间，程序自动计算轮数。两项长度必须一致。
# 8 位日期包含首尾两天，同一天填两次即一天四轮。
# 10 位时次表示起报和预报终点，终点不再同化。例如 2025030106 到 2025030112 只跑一轮。
START_UTC = "20250301"  # 起始日期或首轮同化时刻
END_UTC   = "20250301"  # 结束日期或预报终点

# 2. 同化后始终输出分析场、初始场、更新边界和预报场，以下只控制附加报告。
OUTPUT_CHECK = True        # 每轮输出结果检查，含观测清单、写入数和变量变化，不画图
VERIFY_ANALYSIS = True    # 开启后在主预报前输出同期拟合图、评分及 HTML

PLOT_TIMES = "all"         # 仅在开启分析绘图时生效。all / none / ask / "2025030106,2025030112"

# 3. 资料与输出。默认复用江苏历史工程，换试验时同时换 OUTPUT_ROOT 以隔离旧结果。
JS_PROJECT = HOME / "Jiangsu_Cloud_Radar"  # 江苏工程目录
WRF_DATA_ROOT = JS_PROJECT / "runs" / "jiangsu_wrf_nmc_20250223_20250310" / "cycles"  # 模式资料根目录
# 若自行上传模式文件，将上面一行改为 WRF_DATA_ROOT = BASE / "wrf_data"
OBS = BASE / "obs"             # 其下 AWS、MWR、WIND、SOUND、RADAR，按文件识别站点
RADAR = OBS / "RADAR"  # 云雷达资料目录
OUTPUT_ROOT = BASE / "cycles"  # 每批结果放在该目录下的首时次子目录中
WINDOW_MIN = 30                # 匹配每个同化时刻前后各 30 分钟的资料
MAX_DISTANCE_KM = 20.0         # 雷达与最近模式格点、验证配对的距离限制
USE_CLOUD = True               # 启用江苏云雷达 一维变分。保持 True 使用全部五类
USE_MWR = True                 # 启用微波辐射计反演廓线

# 4. 大型机已有软件。移动安装位置只改这一段。ENV 必须是可由 bash 加载的环境脚本。
ENV = str(HOME / "software" / "env.sh")
PAMTRA_PATH = str(HOME / "software" / "pamtra" / "python")
WRFDA = JS_PROJECT / "software" / "WRFDA_CV5_BUILD_20260921"
WRF = HOME / "apprepo" / "wrf_wps" / "4.5-intelmpi2017" / "app" / "WRF"
MATHLIB = WRF.parent / "mathlib"              # 包含 NetCDF C 和 Fortran 动态库
BE = WRFDA / "var/run/be.dat.cv3"             # 常规观测的背景误差
ERR = WRFDA / "var/obsproc/obserr.txt"        # 常规观测的误差表
COV_DIR = BASE / "cloud_radar"                     # 云雷达求解目录，请另行放入 B、R 矩阵
PARTITION = "kshcnormal"                      # Slurm 分区
TASKS = 4                                     # 单节点 MPI 进程数
MODEL_MODULES = ("compiler/intel/2017.5.239","mpi/intelmpi/2017.4.239")
MPI = ["/public/software/mpi/intelmpi/2017.4.239/intel64/bin/mpirun","-np",str(TASKS)]
# ==================== 配置结束 · 以下为程序内部逻辑 ====================
HOURS=(0,6,12,18)
STEP=timedelta(hours=6)
FORECAST_HOURS=6
FG=str(BASE/"background/%Y%m%d%H/wrfout_d01_%Y-%m-%d_%H_%M_%S")  # 仅预处理演示

def period(start,end):
    if not (isinstance(start,str) and isinstance(end,str) and len(start)==len(end)
            and len(start) in (8,10) and re.fullmatch("[0-9]+",start+end)):
        raise ValueError("起止时间请同时使用 8 位日期 YYYYMMDD 或 10 位时次 YYYYMMDDHH，保留引号")
    daily=len(start)==8
    fmt="%Y%m%d" if daily else "%Y%m%d%H"
    try:
        a=datetime.strptime(start,fmt)
        b=datetime.strptime(end,fmt)+(timedelta(days=1) if daily else timedelta())
    except (ValueError,OverflowError) as exc:
        raise ValueError(f"起止日期或小时不存在 {start} 至 {end}") from exc
    if a.hour not in HOURS or b.hour not in HOURS:raise ValueError("小时仅支持 00、06、12、18 UTC")
    if b<=a:raise ValueError("结束日期不能早于开始日期，10 位预报终点必须晚于起报时次")
    return a.strftime("%Y%m%d%H"),(b-a)//STEP

try:
    FIRST_CYCLE,CYCLE_COUNT=period(START_UTC,END_UTC)
except ValueError as err:
    raise SystemExit("配置错误 "+str(err))
ROOT=OUTPUT_ROOT/FIRST_CYCLE

def plan():
    start=start_utc()
    if type(TASKS) is not int or TASKS<1:raise ValueError("TASKS 应为正整数")
    if type(WINDOW_MIN) is not int or WINDOW_MIN<0:raise ValueError("WINDOW_MIN 应为非负整数")
    if any(type(v) is not bool for v in (OUTPUT_CHECK,VERIFY_ANALYSIS,USE_CLOUD,USE_MWR)):
        raise ValueError("开关请填写 True 或 False")
    if PLOT_TIMES not in ("none","all","ask"):
        for value in PLOT_TIMES.split(","):
            if not re.fullmatch("[0-9]{10}",value):raise ValueError("PLOT_TIMES 的时次必须为 YYYYMMDDHH")
            dt=datetime.strptime(value,"%Y%m%d%H")
            if dt.hour not in HOURS or not start<=dt<start+STEP*CYCLE_COUNT:raise ValueError("绘图时次不在当前同化计划中 "+value)
    print("首轮 UTC",FIRST_CYCLE,"预报终点 UTC",stamp(start+CYCLE_COUNT*STEP),"共",CYCLE_COUNT,"轮")
    print("输入",WRF_DATA_ROOT,"观测",OBS,"结果",ROOT)
    print("结果检查",OUTPUT_CHECK,"分析绘图",VERIFY_ANALYSIS,"绘图时次筛选",PLOT_TIMES)
    if CYCLE_COUNT<=32:
        for i in range(CYCLE_COUNT):
            t=start+i*STEP
            print("同化",stamp(t),"→ 预报至",stamp(t+STEP))
    if (ROOT/"status.json").exists():print("注意：此输出目录已有记录，将复用已完成的轮次。新实验请换 OUTPUT_ROOT。")

def load_dependencies():
    global np,pd,inputs,js_cov
    import importlib
    problems=[]
    for name in ("numpy","pandas","netCDF4","f90nml","scipy","matplotlib"):
        try:importlib.import_module(name)
        except Exception as exc:problems.append(f"{name} ({exc})")
    if problems:raise RuntimeError(f"计算节点 Python {sys.executable}，环境 {ENV}，依赖加载失败 "+", ".join(problems))
    import numpy as np,pandas as pd
    import js_input as inputs, js_cov

if __name__!="__main__":load_dependencies()

@contextlib.contextmanager
def wrf_file(path,mode="r"):
    from netCDF4 import Dataset
    try:
        handle=Dataset(str(path),mode)
    except FileNotFoundError:
        if os.name!="nt" or mode!="r" or not Path(path).is_file():raise
        handle=Dataset("wrf.nc",memory=Path(path).read_bytes())
    with handle as ds:
        ds.set_auto_maskandscale(False)
        yield ds

from functools import lru_cache

def data_root():
    path=Path(WRF_DATA_ROOT).expanduser()
    return (BASE/path).resolve()

@lru_cache(None)
def inventory(root):
    if not root.is_dir():raise FileNotFoundError(f"WRF_DATA_ROOT 不存在 {root}，请指定现有资料目录或创建 wrf_data")
    fg,bc=set(),set()
    def fail(exc):raise exc
    for folder_name,dirs,files in os.walk(root,onerror=fail):
        here=Path(folder_name)
        dirs[:]=[k for k in dirs if here/k not in (BASE/"cycles",ROOT)]
        for k in files:
            if not k.startswith(("wrfinput_d01","wrfout_d01","wrfbdy_d01")):continue
            path=here/k
            if not path.is_file():continue
            (bc if k.startswith("wrfbdy") else fg).add(path)
    print("WRF 搜索目录",root,"背景候选",len(fg),"边界候选",len(bc),flush=True)
    return sorted(fg),sorted(bc)

@lru_cache(None)
def time_index(root):
    from netCDF4 import Dataset
    index={}
    for files in inventory(root):
        for path in files:
            try:
                with Dataset(path) as f:
                    f.set_auto_maskandscale(False)
                    times=[datetime.strptime(row.tobytes().decode().strip("\0 "),"%Y-%m-%d_%H:%M:%S") for row in f["Times"][:]]
                if not times:raise ValueError("Times 为空")
                if not path.name.startswith("wrfbdy") and len(times)!=1:
                    raise ValueError("背景须为单时次文件")
                for q in times:index.setdefault(q,[]).append((times[0],path))
            except Exception as e:print("跳过无法使用的 WRF 文件",path,e,flush=True)
    return index

def first_background(t):
    candidates=time_index(data_root()).get(t,[])
    errors=[]
    for prefix in ("wrfout_d01","wrfinput_d01"):
        good={}
        for _,path in candidates:
            if not path.name.startswith(prefix):continue
            try:
                valid_file(path,t)
                resolve_boundary(t,path)
                good[path.resolve()]=path
            except Exception as e:errors.append(f"{path} {e}")
        if len(good)>1:raise ValueError(f"{t} 有多个合格的 {prefix}，请缩小 WRF_DATA_ROOT 范围 {list(good)}")
        if good:
            selected=next(iter(good.values()))
            print("首轮背景",selected,flush=True)
            return selected
    raise ValueError(f"{data_root()} 无可配套的 {stamp(t)} 单时次背景和边界。"+" | ".join(errors))

def inspect_boundary(path,t,fg):
    from netCDF4 import Dataset
    fmt="%Y-%m-%d_%H:%M:%S"
    with Dataset(path) as b,wrf_file(fg,"r") as f:
        b.set_auto_maskandscale(False)
        _,nz,ny,nx=f["P"].shape
        for key,expected in [("bottom_top",nz),("south_north",ny),("west_east",nx),("bdy_width",5)]:
            if key not in b.dimensions or len(b.dimensions[key])!=expected:
                raise ValueError(f"{key} 网格不符，背景要求 {expected}")
        for k in ("GRID_ID","MAP_PROJ","DX","DY","CEN_LAT","CEN_LON","TRUELAT1","TRUELAT2","STAND_LON"):
            if k not in b.ncattrs() or k not in f.ncattrs() or not np.isclose(float(b.getncattr(k)),float(np.asarray(f.getncattr(k)).item()),atol=1.e-4,rtol=0):
                raise ValueError(f"背景与侧边界的 {k} 不一致")
        def times(key):
            return [datetime.strptime(r.tobytes().decode().strip("\x00 "),fmt) for r in b[key][:]]
        dates=times("Times")
        if t not in dates:raise ValueError(f"缺少起报时刻 {t}，现有 {dates[0]} 至 {dates[-1]}")
        first=dates.index(t)
        next_key=next((k for k in b.variables if k.startswith("md___nextbdytime")),None)
        ends=times(next_key) if next_key else dates[1:]
        if first>=len(ends):raise ValueError("无法确认末条边界的有效时长")
        interval=ends[first]-t
        if interval<=timedelta(0) or STEP%interval:raise ValueError(f"不兼容的边界间隔 {interval}")
        for i in range(first,first+STEP//interval):
            q=t+(i-first)*interval
            if i>=len(ends) or i>=len(dates) or dates[i]!=q or ends[i]!=q+interval:
                raise ValueError(f"边界未连续覆盖至 {t+STEP}")
        for k in ("U_BXS","V_BYS","T_BXS","QVAPOR_BXS","U_BTXS","V_BTYS","T_BTXS","QVAPOR_BTXS"):
            if k not in b.variables:raise ValueError(f"缺少边界变量 {k}")
        return first,int(interval.total_seconds())

def resolve_boundary(t,fg):
    reasons=[]
    matches={}
    for start,path in time_index(data_root()).get(t,[]):
        if not path.name.startswith("wrfbdy_d01"):continue
        try:
            first,seconds=inspect_boundary(path,t,fg)
            matches.setdefault(start,{})[path.resolve()]=(path,first,seconds)
        except Exception as exc:reasons.append(f"{path} {exc}")
    if matches:
        best=matches[max(matches)]
        if len(best)>1:raise ValueError(f"{t} 同一起始时间有多份匹配边界，请缩小 WRF_DATA_ROOT 范围 {list(best)}")
        return next(iter(best.values()))
    raise ValueError(f"{stamp(t)} 无匹配边界，搜索目录 {data_root()}。"+" | ".join(reasons))

def stage_boundary(src,dest,t,index):
    from netCDF4 import Dataset
    if dest.exists():raise FileExistsError(dest)
    if index==0:
        shutil.copyfile(src,dest)
        return
    # Preserve metadata, staggered dimensions, timestamps and tendencies together.
    with Dataset(src) as b,Dataset(dest,"w",format=b.data_model) as out:
        b.set_auto_maskandscale(False)
        attrs={k:b.getncattr(k) for k in b.ncattrs()}
        attrs["START_DATE"]=t.strftime("%Y-%m-%d_%H:%M:%S")
        out.setncatts(attrs)
        for k,dim in b.dimensions.items():
            out.createDimension(k,None if dim.isunlimited() else len(dim)-(index if k=="Time" else 0))
        for key,v in b.variables.items():
            kw={"fill_value":v.getncattr("_FillValue")} if "_FillValue" in v.ncattrs() else {}
            w=out.createVariable(key,v.datatype,v.dimensions,**kw)
            w.setncatts({k:v.getncattr(k) for k in v.ncattrs() if k!="_FillValue"})
            w.set_auto_maskandscale(False)
            selection=tuple(slice(index,None) if k=="Time" else slice(None) for k in v.dimensions)
            w[:]=v[selection] if selection else v[...]

def external(t):
    requested=Path(t.strftime(FG))
    if requested.is_file():return valid_file(requested,t)
    matches=[]
    for f in requested.parent.glob("wrfout_d01*"):
        if not f.is_file():continue
        with wrf_file(f,"r") as h:
            if "Times" in h.variables and len(h["Times"])==1 and h["Times"][0].tobytes().decode()==t.strftime("%Y-%m-%d_%H:%M:%S"):matches.append(f)
    if len(matches)!=1:raise ValueError(f"{requested} 未找到，目录中与 {t} 匹配的单时次 d01 文件数量为 {len(matches)}")
    return valid_file(matches[0],t)

def check():
    print("云雷达矩阵目录",COV_DIR)
    cloud_radar_check()
    sys.path.append(PAMTRA_PATH)
    import importlib.util
    for m in ("f90nml","pyPamtra","scipy","netCDF4","matplotlib"):
        print(m,bool(importlib.util.find_spec(m)))
    for p in (WRFDA/"var/obsproc/obsproc.exe",WRFDA/"var/build/da_wrfvar.exe",WRFDA/"var/build/da_update_bc.exe",WRF/"main/wrf.exe",BE,ERR):
        print(p,p.is_file())

M=-888888.
def field(x): return f"{x:13.5f}{0:7d}"
def fixed(values):
    row="".join(field(v) for v in values)
    if len(row)!=200: raise ValueError(row)
    return row
def mwr(path,t):
    rows=inputs.table(inputs.decode(path.read_bytes()))
    data={r[2]:r for r in rows[3:] if len(r)>12}
    temp,rh=data["11"],data["13"]
    if temp[1]!=rh[1] or abs(datetime.fromisoformat(temp[1])-t)>timedelta(minutes=WINDOW_MIN): raise ValueError(path)
    elev=float(rows[1][3])
    p=float(temp[5])*100
    if not 30000<p<110000: raise ValueError(f"{path} MWR地面气压须为hPa")
    prev_z,prev_t=0.,float(temp[3])+273.15
    b=[]
    for header,a,r in zip(rows[2][11:],temp[11:],rh[11:]):
        if "km" not in header or not a: continue
        z=float(header.split("(")[0])*1000
        T=float(a)+273.15
        if not 170<T<335: continue
        p*=math.exp(-9.81*(z-prev_z)/(287.05*(T+prev_t)*.5))
        prev_z,prev_t=z,T
        humidity=float(r) if r else M
        b.append(fixed([p,z+elev,T,M,M,M,M,M,humidity if 0<humidity<=100 else M,M]))
    if len(b)<2: raise ValueError(f"insufficient MWR levels {path}")
    return b
def observations(t,out):inputs.collect(sys.modules[__name__],t,out)
def reports(p):
    with p.open(encoding="utf-8-sig") as f:
        for line in f:
            h=line.rstrip("\r\n")
            if not h.strip(): continue
            if len(h)!=620: raise ValueError((p,h[:50]))
            kind={"FM-12":"aws","FM-32":"wind","FM-132":"wind","FM-35":"tk","FM-97":"mwr"}[h[120:160].split()[0]]
            if kind=="mwr" and not h[80:120].startswith("MWR_"): raise ValueError("Unexpected aircraft")
            site=h[40:80].strip()
            if site=="-----": site=re.match(r"\d+",h[80:120]).group()
            t=datetime.strptime(h[320:340].strip(),"%Y%m%d%H%M%S")
            body=[]
            for l in f:
                l=l.rstrip("\r\n")
                if l.startswith("-777777.00000"):
                    if len(l) not in (120,200) or not body: raise ValueError("bad end")
                    tail=next(f).rstrip("\r\n")
                    if len(tail)!=21: raise ValueError("bad tail")
                    yield t,kind,site,h,body,l,tail
                    break
                if len(l)!=200: raise ValueError("bad data")
                body.append(l)
            else: raise ValueError("truncated report")
class OutsideGrid(ValueError):pass
def radar_id(code,lat,lon):
    code=str(code).strip()
    if not (-90<=lat<=90 and -180<=lon<=180):raise ValueError("经纬度越界")
    if not code or code in ("-----","/////","00000","-888888"):
        return f"geo_{lat:.5f}_{lon:.5f}"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",code):raise ValueError(f"非法站号 {code!r}")
    return code

def radar_entries(path):
    import struct
    with path.open("rb") as stream:header=stream.read(832)
    if header[:4]==b"RSTM":
        from integrated_radar_qc import _station_metadata,read_mm_bin
        st=_station_metadata(header,0)[0]
        seconds,micros,length=struct.unpack_from("<QII",header,788)
        if 768+length==path.stat().st_size and micros<1000000:
            dt=datetime.fromtimestamp(seconds,timezone.utc).replace(microsecond=micros,tzinfo=None)
            yield radar_id(st.site_code,st.latitude_deg,st.longitude_deg),dt,st.latitude_deg,st.longitude_deg
        else:
            for prof in read_mm_bin(path):
                st=prof.station
                yield radar_id(st.site_code,st.latitude_deg,st.longitude_deg),prof.time_utc.replace(tzinfo=None),st.latitude_deg,st.longitude_deg
    elif path.suffix.lower() in (".csv",".tsv",".txt",".dat",".bin"):
        if path.suffix.lower()==".bin":raise ValueError("无法识别 BIN 文件头，需要 RSTM")
        seen=set()
        for _,r in inputs.rows_for(inputs.decode(path.read_bytes())):
            lat,lon=float(r["lat"]),float(r["lon"])
            key=radar_id(r["site"],lat,lon),inputs.time(r["dt"]),lat,lon
            if key not in seen:
                seen.add(key)
                yield key
        if not seen:raise ValueError("雷达表中无数据")

_INDEX={}
def radar_index(base):
    base=Path(base).resolve()
    if base not in _INDEX:
        groups={};issues=[]
        if not base.is_dir():raise FileNotFoundError(base)
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith("."):continue
            try:
                for site,dt,lat,lon in radar_entries(path):
                    groups.setdefault(site,[]).append((dt,path,lat,lon))
            except Exception as exc:
                issues.append(dict(file=str(path),reason=str(exc)))
        for entries in groups.values():entries.sort()
        if issues:print("雷达目录中有异常文件",len(issues),issues[:3],flush=True)
        _INDEX[base]=groups,issues
    return _INDEX[base]
def discover(t,base=None):
    import bisect
    groups,issues=radar_index(base or RADAR)
    scans={};info=[]
    window=timedelta(minutes=WINDOW_MIN)
    for site,entries in sorted(groups.items()):
        times=[entry[0] for entry in entries]
        lo=bisect.bisect_left(times,t-window)
        hi=bisect.bisect_right(times,t+window)
        row=dict(site=site,status="outside_time_window",candidates=hi-lo)
        info.append(row)
        if lo==hi:continue
        candidates=entries[lo:hi]
        dt,path,lat,lon=min(candidates,key=lambda x:(abs(t-x[0]),x))
        if any(abs(x[2]-lat)>.001 or abs(x[3]-lon)>.001 for x in candidates):
            raise ValueError(f"站号 {site} 在同一时间窗对应多个不同坐标，请检查重复站号")
        row.update(file=str(path),latitude=lat,longitude=lon,time_utc=dt,status="selected")
        scans[site]=path
    return scans,info,issues
def find_scan(t,site,base=None):
    return discover(t,base)[0].get(site)

def scan_data(path,site,t,window=True):
    with path.open("rb") as f:magic=f.read(4)
    if magic==b"RSTM":
        from integrated_radar_qc import read_mm_bin,IntegratedRadarQC
        prof=min((x for x in read_mm_bin(path) if radar_id(x.station.site_code,x.station.latitude_deg,x.station.longitude_deg)==site),key=lambda r:abs(r.time_utc.replace(tzinfo=None)-t))
        st=prof.station
        dt=prof.time_utc.replace(tzinfo=None)
        z=prof.height_agl_m+st.antenna_height_m-st.ground_height_m
        ze=IntegratedRadarQC()._profile_result(prof)[1]
        lat,lon,freq=st.latitude_deg,st.longitude_deg,st.frequency_mhz/1000
    else:
        rows=[r for _,r in inputs.rows_for(inputs.decode(path.read_bytes())) if radar_id(r["site"],float(r["lat"]),float(r["lon"]))==site]
        if not rows:raise ValueError("雷达表中没有目标站")
        dt=min([inputs.time(r["dt"]) for r in rows],key=lambda dt:abs(dt-t))
        rows=[r for r in rows if inputs.time(r["dt"])==dt]
        lat,lon,freq=[float(rows[0][k]) for k in ("lat","lon","freq")]
        z=np.array([float(r["agl"]) for r in rows])
        ze=np.array([float(r["ze"]) for r in rows])
        if not np.isfinite(z).all() or np.any(z<0) or not np.isfinite(ze).all() or np.any(abs(ze)>100):raise ValueError("雷达高度或 dBZ 越界")
    if window and abs(dt-t)>timedelta(minutes=WINDOW_MIN):raise ValueError("云雷达时间不在窗口")
    if not (-90<=lat<=90 and -180<=lon<=180 and 26<=freq<=40):raise ValueError("站点经纬度或 Ka 频率错误")
    return dt,z,ze,lat,lon,freq
@lru_cache(None)
def cloud_radar_config():
    sys.path.insert(0,str(COV_DIR))
    import cloud_radar_assimilation as va
    cfg=json.loads((COV_DIR/"cloud_radar.json").read_text(encoding="utf8"))
    cfg.update(nmc_b_file=COV_DIR/js_cov.BFILE,pamtra_python_path=PAMTRA_PATH)
    return va,cfg

def cloud_radar_check():
    va,cfg=cloud_radar_config()
    js_cov.read_matrices(COV_DIR)
    n=int(cfg["expected_wrf_mass_levels"])
    with np.load(cfg["nmc_b_file"]) as b,np.load(COV_DIR/js_cov.RFILE) as r:
        if any(not np.array_equal(m["model_level"],np.arange(n)) for m in (b,r)):
            raise ValueError("云雷达需要原生层 B 和 R 与模式层编号一致")
        if not np.isfinite(r["bias_dbz"]).all() or not np.isfinite(r["R"]).all() or np.any(r["R"].diagonal()<=0):
            raise ValueError("云雷达 R 或偏差缺失")
    print("江苏云雷达",va.EXPERIMENT,"L-BFGS-B",cfg["maximum_iterations"],"R",COV_DIR/js_cov.RFILE,flush=True)

def prepare(t,fg,scan,SITE,rec=0,native=True):
    va,cfg=cloud_radar_config()
    dt,z,ze,lat,lon,freq=scan_data(scan,SITE,t)
    with wrf_file(fg) as f:
        if f["Times"][rec].tobytes().decode()!=t.strftime("%Y-%m-%d_%H:%M:%S"):raise ValueError("WRF 时间不匹配")
        latitude,longitude=f["XLAT"][rec],f["XLONG"][rec]
        j,i,dist=va.core.nearest_cell(latitude,longitude,lat,lon)
        if dist>MAX_DISTANCE_KM:raise OutsideGrid(f"{SITE} 距最近格点 {dist:.1f} km")
        n=cfg["expected_wrf_mass_levels"] if native else f["P"].shape[1]
        data=va.core.native_wrf_profile(f,rec,j,i,n)
        qv=np.maximum(va.core.column(f,"QVAPOR",rec,j,i),0.)
    rho=data["pressure_hpa"]*100/np.maximum(287.05*data["temperature_k"]*(1+0.61*qv),1.)
    top=cfg["radar_observation_top_km"]
    obs,_=va.core.aggregate_to_native_layers(z/1000,np.where(z/1000<=top,ze,np.nan),
            data["layer_bottom_km"],data["layer_top_km"],linear_z=True)
    obs[data["height_km"]>top]=np.nan
    df=pd.DataFrame(data)
    for k in ("lwc","iwc","rwc","swc","gwc"):df[k+"_bg_g_m3"]=df[k+"_background_g_m3"]
    df["fwc_bg_g_m3"]=df.swc_bg_g_m3+df.gwc_bg_g_m3
    return df.assign(ze_obs_dbz=obs,observed_dbz=obs,height_agl_km=df.height_km,dry_density=rho,
        used_candidate=np.isfinite(obs)&(obs>cfg["ze_assimilation_min_dbz"]),station=SITE,
        case_id=stamp(t)+"_"+str(SITE),data_split="cycle",radar_utc=dt.isoformat()+"Z",wrf_utc=t.isoformat()+"Z",
        lat_grid=latitude[j,i],lon_grid=longitude[j,i],grid_i=i,grid_j=j,distance_km=dist,
        frequency_ghz=freq,source=str(scan))

def export_cloud_radar(df,out):
    # Convert only accepted Cloud radar increments to the individual WRF species.
    df["used_candidate"]=df.ze_assimilated.astype(bool)
    df["bg_dbz"]=df.ze_sim_background_dbz
    df["analysis_dbz"]=df.ze_sim_analysis_dbz
    total=df.fwc_bg_g_m3.to_numpy()
    frac=np.clip(np.divide(df.swc_bg_g_m3.to_numpy(),total,out=np.full(len(df),.7),where=total>1.e-12),.05,.95)
    delta=df.fwc_analysis_g_m3-total
    for key,ratio in (("swc",frac),("gwc",1-frac)):
        df[key+"_analysis_g_m3"]=df[key+"_bg_g_m3"]+delta*ratio
    df.to_csv(out,index=False,mode="x")

def cloud(t,fg,root,invert):
    va,original=cloud_radar_config()
    wd=root/"cloud_radar"
    wd.mkdir()
    cfg=dict(original,work_dir=wd)
    profiles=[];frames=[];manifest=[]
    scans,info,issues=discover(t)
    if issues:pd.DataFrame(issues).to_csv(root/"radar_errors.csv",index=False)
    for row in info:
        site=row["site"]
        if site not in scans:continue
        try:frame=prepare(t,fg,scans[site],site,native=invert)
        except OutsideGrid as exc:
            row.update(status="outside_grid",reason=str(exc))
            continue
        frame.to_csv(root/f"profile_{site}.csv",index=False)
        levels=int(frame.used_candidate.sum())
        row.update(grid_i=int(frame.grid_i.iloc[0]),grid_j=int(frame.grid_j.iloc[0]),
                   distance_km=float(frame.distance_km.iloc[0]),levels=levels,status="prepared")
        if levels<cfg["minimum_observation_levels"]:
            row.update(status="SKIP_TOO_FEW_DETECTED_LEVELS",accepted=False)
            print("Cloud radar",site,row["status"],levels,flush=True)
            continue
        index=len(frames)
        frame["case_index"]=index
        frames.append(frame)
        manifest.append(dict(case_index=index,case_id=frame.case_id.iloc[0],station_id=site))
    if not any("grid_i" in row for row in info):raise ValueError(f"{t} 无可用的模式范围内雷达站")
    if invert and frames:
        cloud_radar_check()
        shutil.copyfile(COV_DIR/js_cov.RFILE,wd/js_cov.RFILE)
        (wd/"R_READY").touch()
        pd.concat(frames,ignore_index=True).to_csv(wd/"prepared_profiles.csv.gz",index=False)
        pd.DataFrame(manifest).to_csv(wd/"assimilation_manifest.csv",index=False)
        for case in manifest:
            site=case["station_id"];cid=case["case_id"];index=case["case_index"]
            va.forward_background(cfg,index)
            va.assimilate(cfg,index)
            summary=json.loads((wd/f"analysis_summary_{cid}.json").read_text(encoding="utf8"))
            row=next(r for r in info if r["site"]==site)
            row.update(summary)
            print("Cloud radar",cid,summary,flush=True)
            if summary["accepted"]:
                path=root/f"analysis_{site}.csv"
                export_cloud_radar(pd.read_csv(wd/f"analysis_{cid}.csv.gz"),path)
                profiles.append(path)
    pd.DataFrame(info).to_csv(root/"radar_stations.csv",index=False)
    return profiles

def insert(analysis,profiles,out):
    from netCDF4 import Dataset
    if out.exists(): raise FileExistsError(out)
    shutil.copyfile(analysis,out)
    changed=[]
    with wrf_file(out,"r+") as f:
        if hasattr(f,"set_auto_mask"):f.set_auto_mask(False)
        groups={}
        for path in profiles:
            df=pd.read_csv(path)
            j,i=int(df.grid_j.iloc[0]),int(df.grid_i.iloc[0])
            if f["Times"][0].tobytes().decode() != df.wrf_utc.iloc[0][:19].replace("T","_"): raise ValueError("wrong analysis time")
            if not np.allclose([f["XLAT"][0,j,i],f["XLONG"][0,j,i]],[df.lat_grid.iloc[0],df.lon_grid.iloc[0]],atol=.0001): raise ValueError("grid mismatch")
            groups.setdefault((j,i),[]).append((path.stem,df))
        for (j,i),members in groups.items():
            masks=np.stack([df.used_candidate.to_numpy(bool) for _,df in members])
            counts=masks.sum(axis=0)
            for name,key in (("QCLOUD","lwc"),("QICE","iwc"),("QRAIN","rwc"),("QSNOW","swc"),("QGRAUP","gwc")):
                v=f[name]
                base=v[0,:,j,i].astype(float)
                increments=np.stack([(df[key+"_analysis_g_m3"]-df[key+"_bg_g_m3"]).to_numpy()/(1000*df.dry_density.to_numpy()) for _,df in members])
                delta=np.where(masks,increments,0.).sum(axis=0)/np.maximum(counts,1)
                take=(counts>0)&(delta!=0)
                new=base.copy()
                new[take]=np.maximum(0,base[take]+delta[take])
                if not np.isfinite(new).all() or np.any(new[take]>.05): raise ValueError("invalid condensate")
                if take.any(): v[0,:,j,i]=new
                after=v[0,:,j,i]
                if not np.allclose(after,new,atol=1e-12): raise ValueError("write failed")
                for k in np.flatnonzero(after!=base):
                    changed.append(["+".join(member[0] for member,used in zip(members,masks[:,k]) if used),name,i,j,int(k),float(base[k]),float(after[k])])
    pd.DataFrame(changed,columns=["profile","variable","i","j","k","old_kgkg","new_kgkg"]).to_csv(out.parent/"increments.csv",index=False)
    if profiles and not changed: raise RuntimeError("no cloud increment")
    print("cloud values updated",len(changed))

def config(t,fg,root):
    import f90nml
    minute=timedelta(minutes=WINDOW_MIN)
    fmt="%Y-%m-%d_%H:%M:%S"
    lo,mid,hi=[x.strftime(fmt) for x in (t-minute,t,t+minute)]
    with wrf_file(fg,"r") as f:
        if f["Times"][0].tobytes().decode()!=mid: raise ValueError("WRF time mismatch")
        def a(key): return np.asarray(f.getncattr(key)).item()
        _,nz,ny,nx=f["P"].shape
        ob=f90nml.read(BASE/"obsproc.nml")
        ob["record1"].update(obs_gts_filename="observations.little_r",gts_from_mmm_archive=False)
        ob["record2"].update(time_window_min=lo,time_analysis=mid,time_window_max=hi)
        ob["record6"]["ptop"]=float(f["P_TOP"][0])
        ob["record7"].update(iproj=a("MAP_PROJ"),phic=a("CEN_LAT"),xlonc=a("CEN_LON"),truelat1=a("TRUELAT1"),truelat2=a("TRUELAT2"),moad_cen_lat=a("MOAD_CEN_LAT"),standard_lon=a("STAND_LON"))
        ob["record8"].update(nestix=ny+1,nestjx=nx+1,dis=a("DX")/1000)
        ob.write(root/"namelist.obsproc",force=True)
        da=f90nml.read(BASE/"da.nml")
        da["wrfvar4"].update(use_synopobs=True,use_soundobs=True,use_profilerobs=True)
        da["wrfvar7"]["cv_options"]=3
        da["wrfvar18"]["analysis_date"]=mid+".0000"
        da["wrfvar21"]["time_window_min"]=lo+".0000"
        da["wrfvar22"]["time_window_max"]=hi+".0000"
        da["domains"].update(e_we=nx+1,e_sn=ny+1,e_vert=nz+1,dx=a("DX"),dy=a("DY"))
        phys={k:a(k.upper()) for k in ("mp_physics","ra_lw_physics","ra_sw_physics","sf_sfclay_physics","sf_surface_physics","bl_pbl_physics","cu_physics","num_land_cat")}
        phys.update(num_soil_layers=f["TSLB"].shape[1],radt=12)
        da["physics"]=phys
        da["dynamics"]["hybrid_opt"]=a("HYBRID_OPT")
        def times(end):
            return {pre+"_"+key:getattr(date,key) for pre,date in [("start",t),("end",end)] for key in ("year","month","day","hour")}
        da["time_control"]=times(t)
        da.write(root/"namelist.input",force=True)
        wr=f90nml.Namelist()
        wr["time_control"]=dict(**times(t+timedelta(hours=FORECAST_HOURS)),run_hours=FORECAST_HOURS,interval_seconds=21600,input_from_file=True,history_interval=60,frames_per_outfile=1,restart=False,io_form_history=2,io_form_input=2,io_form_boundary=2,io_form_restart=2)
        wr["domains"]=dict(da["domains"],max_dom=1,time_step=int(a("DT")) if "DT" in f.ncattrs() and a("DT")>0 else int(5*a("DX")/1000),p_top_requested=int(f["P_TOP"][0]),grid_id=1,parent_id=1,parent_grid_ratio=1,parent_time_step_ratio=1,i_parent_start=1,j_parent_start=1)
        wr["physics"]=phys
        wr["dynamics"]=dict(hybrid_opt=a("HYBRID_OPT"),diff_opt=1,km_opt=4,non_hydrostatic=True)
        wr["bdy_control"]=dict(spec_bdy_width=5,spec_zone=1,relax_zone=4,specified=True,nested=False)
        wr["namelist_quilt"]=dict(nio_tasks_per_group=0,nio_groups=1)
        wr.write(root/"forecast.nml",force=True)
    (root/"parame.in").write_text("""&control_param
 da_file='./wrfvar_output',
 wrf_bdy_file='./wrfbdy_d01',
 domain_id=1,
 cycling=.false.,
 update_low_bdy=.false.,
 update_lateral_bdy=.true.,
 update_lsm=.false.,
 var4d_lbc=.false.,
/
""")
@lru_cache(None)
def model_env():
    # Isolate native model libraries from the running Python/PAMTRA process.
    env=os.environ.copy()
    if MODEL_MODULES:
        script=r"""
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do
        if [ -r "$init" ]; then
            source "$init" >&2
            type module >/dev/null 2>&1 && break
        fi
    done
fi
type module >/dev/null 2>&1 || { echo "module unavailable" >&2; exit 1; }
module purge >&2 || exit 2
for mod in "$@"; do
    module load "$mod" >&2 || exit 3
done
printf '\0FIVEOBS_ENV\0'
env -0
"""
        proc=subprocess.run(["bash","-lc",script,"fiveobs",*MODEL_MODULES],env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        marker=b"\0FIVEOBS_ENV\0"
        if proc.returncode or marker not in proc.stdout:
            raise RuntimeError("计算节点无法加载江苏 WRF 模块 "+" ".join(MODEL_MODULES)+" "+proc.stderr.decode(errors="replace")[-1800:])
        loaded={}
        for pair in proc.stdout.split(marker,1)[1].split(b"\0"):
            if b"=" in pair:
                key,value=pair.split(b"=",1)
                loaded[os.fsdecode(key)]=os.fsdecode(value)
        if not loaded.get("PATH"):raise RuntimeError("Intel 模块返回的 PATH 为空")
        for key,value in loaded.items():
            if key in ("PATH","LD_LIBRARY_PATH","LIBRARY_PATH","LOADEDMODULES") or key.startswith(("I_MPI_","INTEL","MKL","FI_","KMP_")):
                env[key]=value
        print("WRF 模块已加载",*MODEL_MODULES,flush=True)
    mpi_bin=Path(MPI[0]).parent
    def prepend(key,paths):
        env[key]=os.pathsep.join(dict.fromkeys([str(x) for x in paths if x.is_dir()]+[x for x in env.get(key,"").split(os.pathsep) if x]))
    prepend("PATH",[mpi_bin,mpi_bin.parent/"bin",MATHLIB/"bin"])
    prepend("LD_LIBRARY_PATH",[MATHLIB/"lib",MATHLIB/"lib64",mpi_bin.parent/"lib"/"release",mpi_bin.parent/"lib"])
    return env

def check_model_runtime():
    env=model_env()
    problems=[]
    if "intelmpi" in MPI[0] and Path(MPI[0]).name=="mpirun":
        hydra=shutil.which("mpiexec.hydra",path=env["PATH"])
        print("Intel MPI Hydra",hydra,flush=True)
        if not hydra:problems.append(f"找不到 mpiexec.hydra，请检查 {Path(MPI[0]).parent}")
    for exe in (WRFDA/"var/build/da_wrfvar.exe",WRFDA/"var/build/da_update_bc.exe",WRF/"main/wrf.exe",WRFDA/"var/obsproc/obsproc.exe"):
        if not exe.is_file():continue
        result=subprocess.run(["ldd",str(exe)],env=dict(env,LC_ALL="C"),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
        lines=dict.fromkeys(result.stdout.splitlines())
        for line in lines:
            if any(x in line for x in ("libnetcdf","libifcore","libimf","not found")):print(exe.name,line.strip(),flush=True)
            if "not found" in line:problems.append(f"{exe.name} {line.strip()}")
        if result.returncode and not any(k in result.stdout for k in ("not a dynamic executable","statically linked")):
            problems.append(f"ldd {exe} {result.stdout.strip()}")
    if problems:raise RuntimeError(f"预报程序环境检查失败，已检查 {MATHLIB}/lib 和原运行环境\n"+"\n".join(problems))
    print("MPI / NetCDF / Intel 依赖检查通过",flush=True)

def preserve_failed_run(root):
    if not root.exists() or (root/"COMPLETE.json").exists():return
    if root.is_symlink() or not (root/"da.log").is_file() or not (root/"background_source.txt").is_file():
        raise FileExistsError(f"已有未完成目录，请核对并改名保存 {root}")
    archive=root.with_name(root.name+".incomplete_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if archive.exists():raise FileExistsError(archive)
    root.rename(archive)
    print("保留上次未完成的运行目录",archive,flush=True)

def launch(wd,cmd,log):
    print(cmd,flush=True)
    with (wd/log).open("w") as f:
        subprocess.run(list(map(str,cmd)),cwd=wd,stdout=f,stderr=subprocess.STDOUT,check=True,env=model_env())
def tables(folder,wd):
    for src in folder.iterdir():
        if src.is_file() and not src.name.startswith(("namelist","rsl.","wrf","fort.","obs","be.dat","fg","parame","statistics","cost","gts","qc","filtered","analysis")) and src.suffix not in (".exe",".log",".out",".txt.bak") and not (wd/src.name).exists():
            shutil.copyfile(src,wd/src.name)
def export_initial(root,t):
    import hashlib
    src=root/"wrfvar_output"
    with wrf_file(src,"r") as f:
        if f["Times"][0].tobytes().decode()!=t.strftime("%Y-%m-%d_%H:%M:%S"):
            raise ValueError("analysis time mismatch")
        for key in ("QCLOUD","QICE","T","P","U","V","QVAPOR"):
            if key not in f.variables: raise ValueError("missing WRF variable "+key)
    tmp=root/"wrfinput_d01.part"
    shutil.copyfile(src,tmp)
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1048576),b""): h.update(chunk)
        return h.hexdigest()
    checksum=digest(src)
    if checksum!=digest(tmp): raise IOError("initial file copy mismatch")
    tmp.replace(root/"wrfinput_d01")
    (root/"initial.sha256").write_text(checksum+"  wrfinput_d01\n")
    print("Updated initial field",root/"wrfinput_d01")

def cycle(t,mode,selected=True):
    fg=background(t) if mode=="run" else external(t)
    bdy=resolve_boundary(t,fg)[0] if mode=="run" else None
    root=ROOT/(mode+"_"+t.strftime("%Y%m%d%H")+("_cloud" if USE_CLOUD else "_control"))
    if mode=="run" and not bdy.is_file():raise FileNotFoundError(bdy)
    root.mkdir(parents=True,exist_ok=False)
    (root/"matrix_source.txt").write_text(str(COV_DIR))
    (root/"background_source.txt").write_text(str(fg))
    observations(t,root/"observations.little_r")
    config(t,fg,root)
    profiles=cloud(t,fg,root,mode!="prepare") if USE_CLOUD else []
    if mode=="prepare":
        print("检查完成",root,"矩阵",COV_DIR)
        return
    if USE_CLOUD and not profiles:
        (root/"NO_CLOUD_UPDATE").write_text("Cloud radar no accepted cloud profile; see radar_stations.csv")
        print("NO CLOUD UPDATE",flush=True)
    if mode=="cloud":
        if not profiles: raise RuntimeError("无收敛云雷达廓线，未生成分析场")
        insert(fg,profiles,root/"test_column.nc")
        return
    shutil.copyfile(ERR,root/"obserr.txt")
    launch(root,[WRFDA/"var/obsproc/obsproc.exe"],"obsproc.log")
    ascii_obs=root/t.strftime("obs_gts_%Y-%m-%d_%H:%M:%S.3DVAR")
    if not ascii_obs.stat().st_size: raise ValueError("empty OBSPROC")
    shutil.copyfile(ascii_obs,root/"ob.ascii")
    shutil.copyfile(fg,root/"fg")
    shutil.copyfile(BE,root/"be.dat")
    tables(WRFDA/"var/run",root)
    tables(WRF/"run",root)
    launch(root,MPI+[WRFDA/"var/build/da_wrfvar.exe"],"da.log")
    (root/"wrfvar_output").rename(root/"conventional.nc")
    insert(root/"conventional.nc",profiles,root/"wrfvar_output")
    export_initial(root,t)
    print("三维分析场已生成",root/"wrfvar_output",flush=True)
    early_reports(root,t,selected)
    if mode=="analysis": return
    final=forecast(root,t,bdy)
    marker=root/"COMPLETE.tmp"
    marker.write_text(json.dumps(dict(start=stamp(t),valid=stamp(t+STEP),background=str(fg),forecast=str(final)),indent=2))
    marker.replace(root/"COMPLETE.json")
    print("Forecast complete",final)

def stamp(t): return t.strftime("%Y%m%d%H")
def folder(t,mode="run"):
    return ROOT/(mode+"_"+stamp(t)+("_cloud" if USE_CLOUD else "_control"))
def forecast_path(root,t):
    return root/"forecast"/t.strftime("wrfout_d01_%Y-%m-%d_%H:%M:%S")
def valid_file(path,t):
    if not path.is_file():raise FileNotFoundError(path)
    with wrf_file(path,"r") as f:
        if len(f["Times"])!=1 or f["Times"][0].tobytes().decode()!=t.strftime("%Y-%m-%d_%H:%M:%S"):
            raise ValueError(f"WRF time mismatch {path}")
        for k in ("P","PB","T","U","V","QVAPOR","QCLOUD","QICE","PH","PHB","TSLB","XLAT","XLONG","QRAIN","QSNOW","QGRAUP","HGT"):
            if k not in f.variables:raise ValueError(f"Missing {k} in {path}")
    return path
def background(t):
    if stamp(t)==FIRST_CYCLE:
        return first_background(t)
    prev=folder(t-STEP)
    if not (prev/"COMPLETE.json").is_file(): raise RuntimeError(f"Previous forecast not complete: {prev}. Only FIRST_CYCLE may cold start.")
    meta=json.loads((prev/"COMPLETE.json").read_text())
    if meta["valid"]!=stamp(t): raise ValueError("broken chain")
    return valid_file(forecast_path(prev,t),t)
def forecast(root,t,bdy):
    import f90nml
    initial=root/"wrfinput_d01"
    if bdy is None or not bdy.is_file():bdy=resolve_boundary(t,initial)[0]
    offset,seconds=inspect_boundary(bdy,t,initial)
    stage_boundary(bdy,root/"wrfbdy_d01",t,offset)
    if inspect_boundary(root/"wrfbdy_d01",t,initial)!=(0,seconds):raise ValueError("边界切片校验失败")
    (root/"boundary_source.json").write_text(json.dumps(dict(file=str(bdy),first_index=offset,interval_seconds=seconds),indent=2))
    settings=f90nml.read(root/"forecast.nml")
    settings["time_control"]["interval_seconds"]=seconds
    settings.write(root/"forecast.nml",force=True)
    launch(root,[WRFDA/"var/build/da_update_bc.exe"],"bc.log")
    wd=root/"forecast"
    wd.mkdir()
    tables(WRF/"run",wd)
    for s,d in [("forecast.nml","namelist.input"),("wrfinput_d01","wrfinput_d01"),("wrfbdy_d01","wrfbdy_d01")]:
        shutil.copyfile(root/s,wd/d)
    launch(wd,MPI+[WRF/"main/wrf.exe"],"forecast.log")
    final=forecast_path(root,t+STEP)
    if "SUCCESS COMPLETE WRF" not in (wd/"rsl.out.0000").read_text(errors="replace"): raise RuntimeError("WRF incomplete")
    return valid_file(final,t+STEP)

def scores(x,y):
    e=y-x
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.abs(e).mean()),bias=float(e.mean()),
                corr=float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else np.nan)

def plot(frame,out,stamp):
    """Paired version of the Jiangsu 20261124 paper scatter."""
    out.mkdir(parents=True,exist_ok=True)
    data=frame.replace([np.inf,-np.inf],np.nan).dropna(subset=["obs","before","after"])
    if data.empty:raise ValueError("无有限的观测配对")
    data.to_csv(out/"pairs.csv",index=False)
    return draw_groups(((key,g[["obs","before","after"]].to_numpy(float).T) for key,g in data.groupby(["source","variable","unit"])),out,stamp)

def scatter_name(source,var,utc):
    return f"{utc}UTC_{source}_{var}_Before_vs_After.png"

def draw_groups(groups,out,stamp):
    when=datetime.strptime(stamp,"%Y%m%d%H" if stamp.isdigit() else "%Y-%m-%d %H")
    utc=when.strftime("%Y%m%d%H")
    instruments={"AWS":"Automatic weather station","TK":"Radiosonde","MWR":"Microwave radiometer",
                 "WIND":"Wind profiler","RADAR":"Cloud radar"}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogLocator,LogFormatterMathtext,NullFormatter,FixedLocator
    from matplotlib.font_manager import fontManager
    fonts={f.name for f in fontManager.ttflist}
    font=next((k for k in ("Times New Roman","Liberation Serif","STIXGeneral","DejaVu Serif") if k in fonts),"serif")
    summary=[]
    style={"font.family":font,"font.size":9.5,"axes.labelsize":10.5,"mathtext.fontset":"stix",
           "axes.unicode_minus":True}
    with plt.rc_context(style):
        for (source,var,unit),(x,y,z) in groups:
            radar=source=="RADAR" and var=="Ze"
            lo,hi=float(min(x.min(),y.min(),z.min())),float(max(x.max(),y.max(),z.max()))
            if radar:
                lo=min(-60.,20*np.floor(lo/20))
                hi=max(40.,20*np.ceil(hi/20))
                width=2.
            else:
                pad=max((hi-lo)*.07,.2)
                lo-=pad;hi+=pad
                width=(hi-lo)/50
            def counts(v):
                cells=np.floor((np.column_stack((x,v))-lo)/width).astype(int)
                _,idx,number=np.unique(cells,axis=0,return_counts=True,return_inverse=True)
                return number[idx.ravel()]
            colors=[counts(y),counts(z)]
            peak=int(max(c.max() for c in colors))
            norm=LogNorm(1,max(2,peak))
            labels=("Background","1D-Var analysis" if radar else "WRFDA analysis")
            quantity=r"Ka-band $Z_e$" if radar else {"RH":"relative humidity","U":"zonal wind","V":"meridional wind","Speed":"wind speed"}.get(var,var.lower())
            fig=plt.figure(figsize=(8.7,4.95))
            instrument=instruments.get(source,source)
            fig.suptitle(f"{instrument}  |  {quantity[0].upper()+quantity[1:]} before and after assimilation",
                         y=.987,fontsize=13.3,fontweight="bold")
            fig.text(.5,.907,when.strftime("%Y-%m-%d %H:00 UTC"),ha="center",fontsize=11)
            axes=[fig.add_axes([left,.12,3.50/8.7,3.50/4.95]) for left in (.077,.521)]
            values=[]
            for i,(ax,v,c,label) in enumerate(zip(axes,[y,z],colors,labels)):
                order=np.argsort(c,kind="stable")
                ax.scatter(x[order],v[order],c=c[order],s=5.4,cmap="jet",norm=norm,
                           edgecolors="none",alpha=1.,rasterized=True,zorder=2)
                ax.plot([lo,hi],[lo,hi],ls="--",lw=.85,color="#777777",label="1:1",zorder=1)
                m=scores(x,v)
                slope=intercept=np.nan
                if len(x)>1 and np.ptp(x)>0:
                    slope,intercept=np.polyfit(x,v,1)
                    xx=np.array([x.min(),x.max()])
                    ax.plot(xx,slope*xx+intercept,lw=1.05,color="black",label="OLS fit",zorder=3)
                m.update(slope=slope,intercept=intercept,r2=m["corr"]**2)
                values.append(m)
                formula=f"$y={slope:.2f}x{intercept:+.2f}$" if np.isfinite(slope) else "OLS unavailable"
                r2=f"$R^2={m['r2']:.2f}$" if np.isfinite(m["r2"]) else "$R^2$ —"
                note=(f"{formula}   {r2}\nRMSE {m['rmse']:.2f}   MAE {m['mae']:.2f} {unit}\n"
                      f"Bias {m['bias']:+.2f} {unit}\n$n={len(x)}$")
                ax.text(.033,.965,note,transform=ax.transAxes,ha="left",va="top",fontsize=8.1,linespacing=1.08,zorder=5)
                ax.set(xlim=(lo,hi),ylim=(lo,hi))
                if radar:ax.set(xticks=np.arange(lo,hi+1,20),yticks=np.arange(lo,hi+1,20))
                else:ax.locator_params(nbins=5)
                ax.set_aspect("equal",adjustable="box")
                ax.set_xlabel(f"Observed {quantity} ({unit})",labelpad=3.5)
                if i==0:ax.set_ylabel(f"Simulated {quantity} ({unit})",labelpad=4)
                else:ax.tick_params(labelleft=False)
                ax.tick_params(direction="in",length=3,width=.65,pad=3)
                for spine in ax.spines.values():spine.set_linewidth(.65)
                ax.set_title(f"({chr(97+i)}) {label}",loc="left",fontsize=10.5,pad=5,fontweight="normal")
                if i:ax.legend(loc="lower right",frameon=False,fontsize=7.8,handlelength=2.2,borderaxespad=.5,labelspacing=.25)
            cm=plt.cm.ScalarMappable(norm=norm,cmap="jet")
            cax=fig.add_axes([.941,.175,.018,.59])
            bar=fig.colorbar(cm,cax=cax)
            if peak==1:
                bar.ax.clear()
                bar.ax.set_yscale("linear")
                bar.ax.set_ylim(0,1)
                bar.ax.set_facecolor(plt.cm.jet(0.))
                bar.ax.set_yticks([.5]);bar.ax.set_yticklabels(["1"])
                bar.ax.minorticks_off()
                bar.ax.set_xticks([])
            else:
                bar.locator=LogLocator(base=10,subs=(1.,)) if peak>=10 else FixedLocator(sorted({k for k in (1,2,3,5,peak) if k<=peak}))
                bar.formatter=LogFormatterMathtext(base=10) if peak>=10 else matplotlib.ticker.FuncFormatter(lambda v,pos:str(int(v)))
                bar.update_ticks()
                bar.ax.yaxis.set_minor_formatter(NullFormatter())
            bar.ax.tick_params(direction="in",labelsize=8,length=2.5,width=.6)
            bar.ax.set_ylabel(r'Points per $2\times2$ dBZ bin' if radar else f'Points per bin ({width:.3g} × {width:.3g} {unit})',fontsize=9.5,labelpad=5)
            bar.ax.yaxis.set_label_position("right")
            bar.ax.yaxis.tick_right()
            bar.ax.tick_params(direction="in",labelsize=8,length=2.5,width=.6)
            for spine in bar.ax.spines.values():spine.set_linewidth(.65)
            name=out/scatter_name(source,var,utc)
            fig.savefig(name,format="png",dpi=400,facecolor="white",bbox_inches="tight",pad_inches=.10)
            plt.close(fig)
            summary.append(dict(source=source,variable=var,unit=unit,n=len(x),bin_width=width,
                **{k+"_"+side:value for side,m in zip(["before","after"],values) for k,value in m.items()},
                rmse_reduction=values[0]["rmse"]-values[1]["rmse"]))
            print("已绘制",name,"n =",len(x),flush=True)
    with (out/"scores.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary

def sample(f,j,i,surface,pres,height):
    def v(k):return f[k][0,:,j,i].astype(float)
    def s(k):return float(f[k][0,j,i])
    if surface:
        t,p,q,u,w=map(s,["T2","PSFC","Q2","U10","V10"])
    else:
        p=v("P")+v("PB")
        t=(v("T")+300)*(p/1e5)**(287.05/1004.)
        q=v("QVAPOR")
        u=.5*(v("U")+f["U"][0,:,j,i+1])
        w=.5*(v("V")+f["V"][0,:,j+1,i])
        if pres>0:
            axis,target=-np.log(p),-np.log(pres)
        elif height>-500:
            edges=(v("PH")+v("PHB"))/9.81
            axis,target=.5*(edges[1:]+edges[:-1]),height
        else:return {}
        if not axis[0]<=target<=axis[-1]:return {}
        t,p,q,u,w=[np.interp(target,axis,val) for val in (t,p,q,u,w)]
    a,b=s("COSALPHA"),s("SINALPHA")
    return dict(Temperature=t-273.15,Pressure=p/100,RH=100*p*q/(.622+q)/(611.2*np.exp(17.67*(t-273.15)/(t-29.65))),
                U=u*a-w*b,V=u*b+w*a,Speed=np.hypot(u,w))

def matched(reports,path,first,second,valid,maxdist):
    rows=[]
    with wrf_file(first) as a,wrf_file(second) as b:
        for f in (a,b):
            if f["Times"][0].tobytes().decode()!=valid.strftime("%Y-%m-%d_%H:%M:%S"):raise ValueError("verification time")
        for k in ("XLAT","XLONG"):
            if not np.allclose(a[k][0],b[k][0]): raise ValueError("verification grid")
        for dt,kind,site,h,body,*_ in reports(path):
            if h[80:120].startswith("MWR_"):kind="mwr"
            lat,lon=float(h[:20]),float(h[20:40])
            dist=111*np.hypot(a["XLAT"][0]-lat,(a["XLONG"][0]-lon)*np.cos(np.deg2rad(lat)))
            j,i=np.unravel_index(dist.argmin(),dist.shape)
            if dist[j,i]>maxdist:continue
            for row in body:
                p,z,temp,_,speed,direction,u,v,rh,_=[float(row[k:k+13]) for k in range(0,200,20)]
                pair=[sample(f,j,i,kind=="aws",p,z) for f in (a,b)]
                if not all(pair):continue
                vals=[]
                if 160<temp<340:vals.append(("Temperature","degC",temp-273.15))
                if 0<=rh<=100:vals.append(("RH","%",rh))
                if kind=="aws" and p>0:vals.append(("Pressure","hPa",p/100))
                if 0<=speed<150:
                    vals.append(("Speed","m/s",speed))
                    if 0<=direction<=360:
                        vals.extend([("U","m/s",-speed*np.sin(np.radians(direction))),("V","m/s",-speed*np.cos(np.radians(direction)))])
                for var,unit,obs in vals:
                    rows.append(dict(source=kind.upper(),variable=var,unit=unit,site=site,valid=valid,obs_time=dt,
                        pressure_pa=p,height_m=z,obs=obs,before=pair[0][var],after=pair[1][var]))
    return rows


def report_page(out,title,t,content):
    out.mkdir(parents=True,exist_ok=True)
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:16px/1.65 system-ui,sans-serif;color:#153450;max-width:1100px;margin:36px auto;padding:0 18px}
header{border-top:5px solid #007a78;color:#007a78;padding-top:14px;letter-spacing:1px}h1{margin:4px 0}
h2{font-size:20px;margin-top:30px}table{width:100%;font-size:14px;border-collapse:collapse}
td,th{padding:7px;text-align:left;border-bottom:1px solid #d9e5ed}th{background:#e9f3f6}
section{overflow:auto}img{max-width:100%;height:auto}p{color:#415e73}article{break-inside:avoid}</style>"""
    html+=f"<title>{title} · {stamp(t)}</title><body><header>FIVEOBS　/　{t:%Y-%m-%d %H:%M} UTC</header><h1>{title}</h1>"
    tmp=out/"report.html.tmp"
    tmp.write_text(html+content+"</body></html>",encoding="utf8")
    tmp.replace(out/"report.html")
    print("报告已生成",out/"report.html",flush=True)

def table_html(frame):
    return "<section>"+frame.to_html(index=False,border=0,na_rep="—",float_format=lambda x:f"{x:.4g}")+"</section>"

def result_check(root,t):
    import hashlib
    out=root/"verification/check"
    out.mkdir(parents=True,exist_ok=True)
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1048576),b""):h.update(block)
        return h.hexdigest()
    same=digest(root/"wrfvar_output")==digest(root/"wrfinput_d01")
    obs=pd.read_csv(root/"observations.sources.csv",dtype={"station":str})
    rows=[]
    for kind,name in [("aws","地面自动站"),("wind","风廓线雷达"),("tk","探空"),("mwr","微波辐射计")]:
        g=obs[obs.kind==kind]
        rows.append([name,len(g),g.station.nunique(),int(g.levels.sum())])
    inc=pd.read_csv(root/"increments.csv")
    accepted=len(list(root.glob("analysis_*.csv")))
    text=f"<p>分析场与预报初始场逐字节{'一致' if same else '不一致，请检查'}。云雷达通过验收 {accepted} 站，实际写入 {len(inc)} 个水凝物变量值。</p>"
    text+="<h2>常规观测输入</h2>"+table_html(pd.DataFrame(rows,columns=["仪器","报告数","站点数","记录层数"]))
    text+="<p>统计来自预处理后的输入清单。WRFDA 质控后实际使用量需查同化诊断文件。</p>"
    if (root/"NO_CLOUD_UPDATE").exists():
        text+="<p><strong>常规分析完成，本时次未写入云雷达增量。</strong>请查看逐站原因。暂无云雷达更新不能用于判定预报优劣。</p>"
    station=root/"radar_stations.csv"
    if station.exists():
        df=pd.read_csv(station,dtype={"site":str})
        labels={"SKIP_TOO_FEW_DETECTED_LEVELS":"观测有效层不足，跳过",
                "SKIP_TOO_FEW_MATCHED_NATIVE_LAYERS":"观测与背景匹配层不足，跳过",
                "outside_time_window":"时间窗内无资料","outside_grid":"超出匹配范围"}
        def describe(row):
            code=str(row.get("status",""))
            if code=="COMPLETE":
                return "反演通过验收" if str(row.get("accepted","")).lower()=="true" else "已反演，未达到增量验收标准"
            return labels.get(code,code)
        if not df.empty:df["status"]=df.apply(describe,axis=1)
        if "accepted" in df:df["accepted"]=df.accepted.map({True:"通过",False:"未采用"})
        cols=dict(site="站号",status="处理状态",levels="检测层",observation_levels="匹配层",iterations="迭代",accepted="验收",cost_reduction_fraction="代价降幅（比例）")
        text+="<h2>云雷达逐站结果</h2>"+table_html(df[[k for k in cols if k in df]].rename(columns=cols))
    changes=[]
    with wrf_file(root/"fg") as bg,wrf_file(root/"wrfvar_output") as an:
        for f in (bg,an):
            if f["Times"][0].tobytes().decode()!=t.strftime("%Y-%m-%d_%H:%M:%S"):raise ValueError("检查发现分析时刻不一致")
        for name in ("T","U","V","QVAPOR","QCLOUD","QICE","QRAIN","QSNOW","QGRAUP"):
            x,y=bg[name][0],an[name][0]
            if x.shape!=y.shape:raise ValueError(name+" 网格不一致")
            delta=y.astype(float)-x
            ok=np.isfinite(delta)
            changes.append([name,int((~ok).sum()),int(np.count_nonzero(ok&(delta!=0))),float(np.max(np.abs(delta[ok]))) if ok.any() else np.nan])
    data=pd.DataFrame(changes,columns=["WRF 变量","非有限差值数","变化值数","最大绝对增量"])
    data.to_csv(out/"field_changes.csv",index=False,encoding="utf-8-sig")
    text+="<h2>最终分析场减背景场</h2><p>采用 WRF 原始单位。T 是扰动位温，U、V 保留交错网格。变化数量不代表精度改善。</p>"+table_html(data)
    report_page(out,"同化结果检查",t,text)

def paired_page(out,valid):
    import base64

    title="分析场与同期观测的拟合"
    text=("<p>左图为背景，右图为分析。常规资料使用三维场插值，云雷达使用通过验收的一维剖线及其 PAMTRA 模拟值。同期观测可能已参与同化，不能据此判断预报是否改善。</p>")

    data=pd.read_csv(out/"scores.csv")
    cols=dict(source="来源",variable="变量",unit="单位",n="样本",rmse_before="原 RMSE",rmse_after="新 RMSE",rmse_reduction="RMSE 降幅",bias_after="新偏差",corr_after="新相关")
    text+="<p>RMSE 降幅为前者减后者，正数表示该组均方根误差减小。单点或常量样本不计算相关系数。无配对的仪器不列入评分。</p>"
    data["误差变化"]=np.select([data.rmse_reduction>0,data.rmse_reduction<0],["RMSE 降低","RMSE 升高"],default="RMSE 不变")
    cols["误差变化"]="误差变化"
    text+=table_html(data[list(cols)].rename(columns=cols))
    text+="<h2>观测与模拟值</h2><p>灰色虚线为一比一线。黑线为 OLS 拟合。颜色为分箱实际样本数，每对图共用对数色标。云雷达每格 2 × 2 dBZ。</p>"
    for row in data.itertuples():
        import html
        text+=f"<h3>{html.escape(str(row.source))} · {html.escape(str(row.variable))}</h3>"
        png=(out/scatter_name(row.source,row.variable,stamp(valid))).read_bytes()
        text+='<article><img alt="paired scatter" src="data:image/png;base64,'+base64.b64encode(png).decode()+'"></article>'
    report_page(out,title,valid,text)

def optional_report(root,t,stage):
    import traceback
    error=root/("verification_"+stage+"_error.txt")
    try:
        if stage=="check":result_check(root,t)
        elif stage=="fit":analysis_fit(root,t)
        else:raise ValueError("Unsupported report type")
        error.unlink(missing_ok=True)
    except Exception:
        error.write_text(traceback.format_exc(),encoding="utf8")
        print("报告失败，主流程继续",stage,error,flush=True)
        traceback.print_exc()

def early_reports(root,t,selected):
    if OUTPUT_CHECK:optional_report(root,t,"check")
    if VERIFY_ANALYSIS and selected:optional_report(root,t,"fit")

def analysis_fit(root,t):
    stage="fit"
    out=root/"verification"/stage
    out.mkdir(parents=True,exist_ok=True)
    (out/"WAITING").write_text("Generating "+stage+" "+stamp(t))
    valid=t
    a,b=root/"fg",root/"wrfvar_output"
    obs=root/"observations.little_r"

    rows=matched(reports,obs,a,b,valid,MAX_DISTANCE_KM)
    if USE_CLOUD:
        for result in sorted(root.glob("analysis_*.csv")):
            site=result.stem[9:]
            f=pd.read_csv(result)
            x,y=f.bg_dbz.to_numpy(),f.analysis_dbz.to_numpy()
            active=f.used_candidate.to_numpy(bool)

            for k in np.flatnonzero(active):
                rows.append(dict(source="RADAR",variable="Ze",unit="dBZ",site=site,valid=valid,obs_time=f.radar_utc.iloc[k],
                    height_m=1000*f.height_km.iloc[k],obs=f.observed_dbz.iloc[k],before=x[k],after=y[k]))
    if not rows:
        (out/"WAITING").write_text("No paired observations at "+stamp(valid))
        print("没有可配对样本",valid,flush=True)
        return
    plot(pd.DataFrame(rows),out,valid.strftime("%Y-%m-%d %H"))
    paired_page(out,valid)
    (out/"WAITING").unlink(missing_ok=True)

def decision(t,answer):
    if answer=="ask":
        if not sys.stdin.isatty():raise ValueError("Use --plots or --no-plots for noninteractive jobs")
        return input(f"{stamp(t)} UTC 输出分析场拟合图及评分？[y/N] ").strip().lower() in ("y","yes","是")
    return answer=="all" or stamp(t) in answer.split(",")
def chain(start,count,selected):
    if count<1 or start.hour not in HOURS: raise ValueError("Use positive count and 00/06/12/18 UTC")
    for n in range(count):
        t=start+n*STEP
        root=folder(t)
        chosen=decision(t,selected)
        if (root/"COMPLETE.json").exists():
            background(t+STEP)
            print("复用已完成预报",root,flush=True)
            early_reports(root,t,chosen)
        else:
            preserve_failed_run(root)
            cycle(t,"run",chosen)


def submit(t,mode,count=1,plots=""):
    import shlex
    args=["python3",str(BASE/"pipeline.py"),mode,stamp(t)]
    if mode=="run":
        times=[t+i*STEP for i in range(count)]
        chosen=[stamp(q) for q in times if decision(q,plots)]
        args += ["--count",str(count),"--plots",",".join(chosen) or "none"]
    cmd=shlex.join(args)
    subprocess.run(["sbatch","-p",PARTITION,"-N","1","-n",str(TASKS),"-J","fiveobs_"+stamp(t),"--wrap","set -e; . "+shlex.quote(ENV)+"; "+cmd],check=True)
def demo(t):
    import tempfile
    global ROOT
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        original=ROOT
        ROOT=Path(tmp)
        try:
            cycle(t,"prepare")
            src=folder(t,"prepare")
            profiles=sorted(src.glob("profile_*.csv"))
            if not profiles: raise ValueError("没有匹配雷达，请检查目录、日期、站号和文件名")
            frames=pd.concat([pd.read_csv(f) for f in profiles],ignore_index=True)
            target=BASE/"demo_output"/stamp(t)
            target.mkdir(parents=True,exist_ok=True)
            audit=frames[["station","height_agl_km","observed_dbz","model_level","used_candidate"]]
            audit.to_csv(src/"match.csv",index=False)
            fg=external(t)
            data=matched(reports,src/"observations.little_r",fg,fg,t,MAX_DISTANCE_KM)
            if data:pd.DataFrame(data).drop(columns=["after"]).rename(columns={"before":"background"}).to_csv(src/"background_check.csv",index=False)
            (src/"matrix_source.txt").write_text(str(COV_DIR))
            for file in src.iterdir():
                if file.is_file():shutil.copyfile(file,target/file.name)
            print("DEMO PASS",target,"站数",len(profiles),"可用层",int(frames.used_candidate.sum()),"仅预处理")
        finally:ROOT=original
def preflight(t,n):
    import importlib.util
    from netCDF4 import Dataset
    errors=[]
    if t.hour not in HOURS or n<1:raise ValueError("只允许 00、06、12、18 UTC，count 至少为 1")
    sys.path.append(PAMTRA_PATH)
    if USE_CLOUD:
        cloud_radar_check()
        try:
            import pyPamtra
            print("pyPamtra",getattr(pyPamtra,"__file__",PAMTRA_PATH),flush=True)
        except Exception as exc:errors.append(f"pyPamtra 导入失败 {exc}，请检查 ENV、PAMTRA_PATH 及编译环境")
    for f in [WRFDA/"var/obsproc/obsproc.exe",WRFDA/"var/build/da_wrfvar.exe",WRFDA/"var/build/da_update_bc.exe",WRF/"main/wrf.exe",ERR,BE,Path(ENV)]:
        if not f.is_file():errors.append(f"缺少 {f}")
        elif f.suffix==".exe" and not os.access(f,os.X_OK):errors.append(f"不可执行 {f}")
    for name in (MPI[0],):
        if not shutil.which(name,path=model_env()["PATH"]):errors.append("找不到 "+name)
    check_model_runtime()
    try:
        fg=background(t)
        if USE_CLOUD:
            with wrf_file(fg) as f:
                if f["P"].shape[1]!=cloud_radar_config()[1]["expected_wrf_mass_levels"]:raise ValueError("江苏云雷达 正式预报要求64个原生模式层")
    except Exception as exc:fg=None;errors.append(str(exc))
    for i in range(n):
        q=t+i*STEP
        if fg:
            try:print("边界选择",stamp(q),resolve_boundary(q,fg),flush=True)
            except Exception as exc:errors.append(str(exc))
        import tempfile
        try:
            with tempfile.TemporaryDirectory() as tmp:observations(q,Path(tmp)/"test.little_r")
            if USE_CLOUD:
                scans=list(discover(q)[0].items())
                if not any(path for site,path in scans):errors.append(f"{q} 无雷达")
                for site,path in scans:
                    if path:
                        try:scan_data(path,site,q)
                        except Exception as e:errors.append(f"{q} {path} {e}")
        except Exception as exc:errors.append(f"{q} {exc}")
    if errors:raise RuntimeError("运行条件未满足，逐项检查\n"+"\n".join(errors))
    print("PREFLIGHT PASS")
def start_utc():
    if not isinstance(FIRST_CYCLE,str) or not re.fullmatch(r"[0-9]{10}",FIRST_CYCLE):
        raise ValueError("FIRST_CYCLE 格式应为 YYYYMMDDHH（UTC 十位数字）")
    try:
        t=datetime.strptime(FIRST_CYCLE,"%Y%m%d%H")
    except ValueError as e:
        raise ValueError(f"起报日期不存在或小时不合法 {FIRST_CYCLE}") from e
    if t.hour not in HOURS or type(CYCLE_COUNT) is not int or CYCLE_COUNT<1:
        raise ValueError("起报小时只支持 00/06/12/18 UTC，CYCLE_COUNT 应为正整数")
    return t

def finished_batch(start):
    return all((folder(start+i*STEP)/"COMPLETE.json").is_file() for i in range(CYCLE_COUNT))

def entry():
    """Only standard library is required on the Slurm login node."""
    import shlex
    start=start_utc()
    if any(type(flag) is not bool for flag in (OUTPUT_CHECK,VERIFY_ANALYSIS)):raise ValueError("报告开关必须为 True 或 False")
    if PLOT_TIMES not in ("ask","all","none") and not re.fullmatch(r"\d{10}(,\d{10})*",PLOT_TIMES):
        raise ValueError("请检查 PLOT_TIMES")
    print("UTC 批次",stamp(start),"至",stamp(start+CYCLE_COUNT*STEP),"共",CYCLE_COUNT,"轮，末时刻为预报终点")
    missing=[]
    if not Path(ENV).is_file():missing.append(str(ENV))
    if USE_CLOUD:
        for name in ("nmc_four_category_B.npz","R_diagonal_native_wrf_level.npz"):
            if not (COV_DIR/name).is_file():missing.append(str(COV_DIR/name))
    if not finished_batch(start):
        fields,boundaries=inventory(data_root())
        if not fields:missing.append(f"{data_root()} 下未找到 wrfinput_d01* 或 wrfout_d01*")
        if not boundaries:missing.append(f"{data_root()} 下未找到 wrfbdy_d01*")
    if missing:raise FileNotFoundError("缺少预先准备的输入，请检查 pipeline.py 顶部路径：\n"+"\n".join(missing))
    times=[start+i*STEP for i in range(CYCLE_COUNT)]
    plots=",".join(stamp(t) for t in times if VERIFY_ANALYSIS and decision(t,PLOT_TIMES)) or "none"
    ROOT.mkdir(parents=True,exist_ok=True)
    command='set -e; source '+shlex.quote(ENV)+'; cd '+shlex.quote(str(BASE))+'; exec '+shlex.join(["python3","-u",str(BASE/"pipeline.py"),"_worker",plots])
    if os.environ.get("SLURM_JOB_ID"):
        return subprocess.run(["bash","-c",command],check=True)
    if not shutil.which("sbatch"):raise RuntimeError("请在可运行 sbatch 的大型机登录节点执行")
    log=str(ROOT/"slurm-%j.log")
    job=subprocess.run(["sbatch","--parsable","-p",PARTITION,"-N","1","-n",str(TASKS),"-J","FiveObs_"+FIRST_CYCLE,
        "--output",log,"--error",log,"--wrap","exec bash -c "+shlex.quote(command)],check=True,stdout=subprocess.PIPE,text=True).stdout.strip().split(";")[0]
    print("已提交 Slurm 作业",job,"共",CYCLE_COUNT,"轮，同化起点",FIRST_CYCLE,"UTC")
    print("日志",log.replace("%j",job))
    print("运行汇总",ROOT/("reports_status.json" if finished_batch(start) else "status.json"))

def automatic(plots):
    import fcntl
    start=start_utc()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"cycle.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        replay=finished_batch(start)
        status_file="reports_status.json" if replay else "status.json"
        state=dict(reports_only=replay,job=os.getenv("SLURM_JOB_ID"),start=FIRST_CYCLE,cycles=CYCLE_COUNT,matrices=str(COV_DIR),completed=[])
        def status(stage):
            state["stage"]=stage
            tmp=ROOT/"status.tmp"
            tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf8")
            tmp.replace(ROOT/status_file)
        try:
            status("loading_dependencies")
            load_dependencies()
            status("checking")
            if not replay:preflight(start,CYCLE_COUNT)

            for i in range(CYCLE_COUNT):
                t=start+i*STEP
                status("running "+stamp(t))
                chain(t,1,plots)
                wd=folder(t)
                state["completed"].append(dict(utc=stamp(t),output=str(wd),cloud_update=USE_CLOUD and not (wd/"NO_CLOUD_UPDATE").exists(),
                    verification_error=any((wd/("verification_"+k+"_error.txt")).exists() for k in ("check","fit")),
                    waiting=[k for k in ("fit",) if (wd/"verification"/k/"WAITING").exists()],
                    reports=[str(wd/"verification"/k/"report.html") for k in ("check","fit") if (wd/"verification"/k/"report.html").exists() and not (wd/"verification"/k/"WAITING").exists() and not (wd/("verification_"+k+"_error.txt")).exists()]))
            status("complete")
            print("已有预报的报告任务结束" if replay else "全部循环预报完成",ROOT/status_file)
        except Exception as e:
            state["error"]=str(e)
            status("failed")
            raise

def redraw(utc):
    import shlex
    if not re.fullmatch(r"[0-9]{10}",utc):raise ValueError("UTC 格式为 YYYYMMDDHH")
    t=datetime.strptime(utc,"%Y%m%d%H")
    root=folder(t)
    fit=root/"verification"/"fit"
    if not (fit/"pairs.csv").is_file() and not any(root.glob("analysis_*.csv")):
        raise FileNotFoundError(f"找不到 {fit}/pairs.csv 或单站分析文件，请核对 FIRST_CYCLE 与 ROOT")
    print("OLS_v3 开始",datetime.now().isoformat(timespec="seconds"),"输入目录",fit,flush=True)
    if not os.environ.get("SLURM_JOB_ID") and shutil.which("sbatch"):
        # Submission does not require any scientific Python packages.
        exe=shlex.quote(sys.executable)
        cmd=('original='+exe+'; source '+shlex.quote(ENV)+' || exit 1; cd '+shlex.quote(str(BASE))+' || exit 1; '
             'for py in "$(command -v python3)" "$original" "${CONDA_PYTHON_EXE:-}" "$HOME/miniconda3/bin/python"; do '
             'if [ -x "$py" ] && "$py" -c "import numpy,matplotlib" 2>/dev/null; then exec "$py" -u '+
             shlex.join([str(BASE/"pipeline.py"),"_redraw",utc])+'; fi; done; echo "缺少可加载 numpy 和 matplotlib 的 Python"; exit 1')
        log=str(ROOT/"redraw-%j.log")
        job=subprocess.run(["sbatch","--parsable","-p",PARTITION,"-N","1","-n","1","-J","OLS_"+utc,
            "--output",log,"--error",log,"--wrap","exec bash -c "+shlex.quote(cmd)],
            check=True,stdout=subprocess.PIPE,text=True).stdout.strip().split(";")[0]
        print("重绘作业已提交",job,"日志",log.replace("%j",job),flush=True)
        print("输出目录",fit/("OLS_v3_"+job),flush=True)
        return
    redraw_worker(utc)

def redraw_worker(utc):
    global np
    import base64,html
    print("重绘计算开始",datetime.now().isoformat(),sys.executable,flush=True)
    import numpy as np
    t=datetime.strptime(utc,"%Y%m%d%H")
    root=folder(t)
    fit=root/"verification"/"fit"
    pairs=fit/"pairs.csv"
    rows=[]
    def add(row):
        for k in ("source","variable"):
            if not re.fullmatch("[A-Za-z0-9_-]+",row[k]):raise ValueError("配对文件来源或变量名不合法")
        if all(math.isfinite(float(row[k] or "nan")) for k in ("obs","before","after")):rows.append(row)
    if pairs.is_file():
        with pairs.open("r",encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):add(row)
    if not any(r["source"]=="RADAR" and r["variable"]=="Ze" for r in rows):
        for path in sorted(root.glob("analysis_*.csv")):
            with path.open("r",encoding="utf-8-sig",newline="") as stream:
                for r in csv.DictReader(stream):
                    if r["used_candidate"].lower() in ("true","1"):
                        add(dict(source="RADAR",variable="Ze",unit="dBZ",site=path.stem[9:],valid=utc,
                                 obs=r["observed_dbz"],before=r["bg_dbz"],after=r["analysis_dbz"]))
    if not rows:raise ValueError(f"{fit} 无有效配对")
    tag=os.getenv("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=fit/("OLS_v3_"+tag)
    out.mkdir(parents=True,exist_ok=False)
    print("输出目录",out,flush=True)
    with (out/"pairs.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    groups={}
    for r in rows:
        key=(r["source"],r["variable"],r["unit"])
        groups.setdefault(key,[]).append([float(r[k]) for k in ("obs","before","after")])
    keys=sorted(groups,key=lambda k:(k[0]!="RADAR",k))
    summary=draw_groups(((k,np.asarray(groups[k]).T) for k in keys),out,utc)
    text="<p>OLS v3 · 左图为背景，右图为分析。蓝色到红色表示分箱内配对样本由少到多。分析拟合不能代替预报检验。</p>"
    for m in summary:
        name=m["source"]+"_"+m["variable"]
        image=base64.b64encode((out/scatter_name(m["source"],m["variable"],utc)).read_bytes()).decode()
        text+=f'<h2>{html.escape(name)}</h2><img src="data:image/png;base64,{image}">'
    report_page(out,"同化前后观测配对",t,text)
    (out/"DONE.txt").write_text(datetime.now().isoformat(),encoding="utf8")
    print("重绘完成",datetime.now().isoformat(),len(keys),"组",out,flush=True)

def main():
    if len(sys.argv)==3 and sys.argv[1]=="redraw":return redraw(sys.argv[2])
    if len(sys.argv)==3 and sys.argv[1]=="_redraw":return redraw_worker(sys.argv[2])
    if len(sys.argv)==2 and sys.argv[1]=="plan":return plan()
    if len(sys.argv)==1:
        plan()
        return entry()
    if sys.argv[1]=="_worker":
        print("计算节点 Python",sys.executable,sys.version,flush=True)
        return automatic(sys.argv[2])
    load_dependencies()
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["demo","preflight","prepare","cloud","analysis","run","daily","submit","auto","check","probe","verify"])
    parser.add_argument("date",nargs="?")
    parser.add_argument("stage",nargs="?",default="run",choices=["prepare","cloud","analysis","run","verify"])
    parser.add_argument("--count",type=int,default=1)
    parser.add_argument("--plots",default=PLOT_TIMES,help="none, ask, all or comma-separated UTC start times")
    parser.add_argument("--no-plots",action="store_const",const="none",dest="plots")
    a=parser.parse_args()
    mode=a.action
    if mode=="preflight":return preflight(datetime.strptime(a.date or FIRST_CYCLE,"%Y%m%d%H"),a.count)
    if mode=="demo":
        q=datetime.strptime(a.date or FIRST_CYCLE,"%Y%m%d%H")
        if q.hour not in HOURS:raise ValueError("示例时次必须为 00、06、12、18 UTC")
        return demo(q)
    if mode in ("check","probe"):
        check()
        if mode=="probe":
            subprocess.run(["find",str(Path.home()),"-type","f","(","-name","da_wrfvar.exe","-o","-name","obsproc.exe","-o","-name","da_update_bc.exe","-o","-name","wrf.exe","-o","-name","wrfbdy_d01*","-o","-name","be.dat.cv3","-o","-name","obserr.txt",")","-print"])
        return
    if mode=="daily" and a.stage!="run":parser.error("daily 仅用于循环预报")
    if a.plots not in ("none","ask","all") and not re.fullmatch(r"\d{10}(,\d{10})*",a.plots):parser.error("Invalid --plots")
    if mode=="auto":
        now=datetime.now(timezone.utc).replace(tzinfo=None)-timedelta(minutes=WINDOW_MIN)
        t=now.replace(hour=max(h for h in HOURS if h<=now.hour),minute=0,second=0,microsecond=0)
    else:
        if not a.date:parser.error("UTC date required")
        t=datetime.strptime(a.date,"%Y%m%d" if mode=="daily" else "%Y%m%d%H")
    if t.hour not in HOURS or a.count<1:parser.error("invalid cycle")
    if mode in ("daily","submit","auto"):submit(t,a.stage,4 if mode=="daily" else a.count,a.plots)
    elif mode=="run":chain(t,a.count,a.plots)
    elif mode=="verify":
        early_reports(folder(t),t,True)

    else:cycle(t,mode)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        error=f"{type(exc).__name__}: {exc}"
        print("ERROR",error,file=sys.stderr)
        log=BASE/("error_"+datetime.now().strftime("%Y%m%d_%H%M%S")+f"_{os.getpid()}.log")
        try:
            log.write_text(str(sys.argv)+"\n"+traceback.format_exc(),encoding="utf8")
            print("详情",log,file=sys.stderr)
        except OSError:traceback.print_exc()
        raise SystemExit(1)
