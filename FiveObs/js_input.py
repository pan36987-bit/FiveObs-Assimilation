"""File signatures, field aliases and explicit meteorological units."""
import re,io,csv,math
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
import numpy as np

def decode(raw):
    for codec in ("utf-8-sig","gb18030"):
        try:return raw.decode(codec)
        except UnicodeError:pass
    raise ValueError("文本须 UTF-8 或 GB18030")
def table(text):
    first=text.splitlines()[0]
    sep=max([",",";","\t","|"],key=first.count)
    if not first.count(sep):raise ValueError("无法识别表头或分隔符")
    return list(csv.reader(io.StringIO(text),delimiter=sep))
def time(v):
    if re.fullmatch(r"\d{14}",v):return datetime.strptime(v,"%Y%m%d%H%M%S")
    val=pd.Timestamp(v)
    if pd.isna(val):raise ValueError("缺少有效观测时间")
    if val.tzinfo:val=val.tz_convert("UTC").tz_localize(None)
    return val.to_pydatetime()
def head(kind,site,t,lat,lon,elev,n):
    if not (-90<=lat<=90 and -180<=lon<=180 and -500<=elev<10000 and 0<len(site)<=35 and site.isascii()):raise ValueError(f"站点信息不合法 {site} {lat} {lon} {elev}")
    typ=dict(aws="FM-12 SYNOP",wind="FM-132 PROFILER",tk="FM-35 TEMP",mwr="FM-35 TEMP")[kind]
    name=kind.upper()+"_"+site
    key=("M" if kind=="mwr" else "")+site
    return (f"{lat:20.5f}{lon:20.5f}{key:<40}{name:<40}{typ:<40}{'CHINA':<40}{elev:20.5f}"+
        "".join(f"{v:10d}" for v in (n,0,0,1,0))+("         F" if kind=="aws" else "         T")+"         F"*2+
        f"{-888888:10d}"*2+f"{t.strftime('%Y%m%d%H%M%S'):>20}"+f"{-888888.:13.5f}{0:7d}"*14)
names={
"site":"station_id_c station site station_id 站号","lat":"lat latitude 纬度","lon":"lon longitude 经度",
"dt":"datetime time utc time_utc timestamp 时间","p":"prs prs_hwc pressure_hpa p_hpa 气压","pa":"pressure_pa",
"t":"tem temp_c temperature_c 气温","kelvin":"temperature_k","rh":"rhu rh rh_pct 相对湿度",
"z":"gph height_msl_m height_m","s":"win_s_avg_1mi win_s speed_ms wind_speed_ms 风速",
"d":"win_d_avg_1mi win_d direction_deg wind_direction_deg 风向","site_elevation":"station_elevation_m altitude_m",
"kind":"kind type source","ze":"ze_dbz reflectivity_dbz dbz","agl":"height_agl_m","freq":"frequency_ghz"}
alias={x:key for key,keys in names.items() for x in keys.split()}
def rows_for(text):
    data=table(text)
    columns=[alias.get(k.strip().lower(),k.strip().lower()) for k in data[0]]
    if len(set(columns))!=len(columns):raise ValueError("重复字段或单位冲突")
    missing={"site","dt","lat","lon"}-set(columns)
    if missing:raise ValueError("缺少字段 "+str(sorted(missing)))
    for i,row in enumerate(data[1:],2):
        if not row:continue
        if len(row)!=len(columns):raise ValueError(f"第{i}行字段数与表头不同")
        yield i,dict(zip(columns,[v.strip() for v in row]))
def number(row,key,low,high,default=-888888.):
    a=row.get(key,"")
    if a in ("","NA","NaN","-888888","-888888.0","/////","999999"):return default
    v=float(a)
    if not low<=v<=high:raise ValueError(f"{key}={a} 超限，范围 [{low},{high}]")
    return v
def parse(path,p,t):
    text=decode(path.read_bytes())
    if not text.strip():raise ValueError("空文件")
    first=text.splitlines()[0]
    if len(first)==620 and first[120:123]=="FM-":
        for dt,k,site,h,b,*_ in p.reports(path):
            if h[80:120].startswith("MWR_"): k="mwr";site=site.removeprefix("M")
            if abs(t-dt)<=p.timedelta(minutes=p.WINDOW_MIN):
                if not (-90<=float(h[:20])<=90 and -180<=float(h[20:40])<=180):raise ValueError("LITTLE_R 经纬度无效")
                for line in b:
                    if not all(math.isfinite(float(line[i:i+13])) for i in range(0,200,20)):raise ValueError("LITTLE_R 存在非有限值")
                yield k,site,dt,h,b
        return
    if first.upper().startswith("MWR"):
        r=table(text)
        site,lon,lat,elev=r[1][:4];dt=time(r[3][1])
        if abs(dt-t)>p.timedelta(minutes=p.WINDOW_MIN):return
        if path.parent.name.isdigit() and len(path.parent.name)==5 and site!=path.parent.name:raise ValueError("MWR 站号和目录不符")
        b=p.mwr(path,t)
        yield "mwr",site,dt,head("mwr",site,dt,float(lat),float(lon),float(elev),len(b)),b
        return
    if first.startswith("WNDROBS"):
        lines=text.splitlines()
        site,lon,lat,elev,_,stamp=lines[1].split()[:6];dt=time(stamp);b=[]
        if abs(dt-t)>p.timedelta(minutes=p.WINDOW_MIN):return
        for line in lines[3:]:
            vals=line.split()
            if len(vals)<3 or "/" in "".join(vals[:3]):continue
            z,d,s=map(float,vals[:3])
            if not (0<=d<=360 and 0<=s<150 and 0<=z<35000):raise ValueError("风速、方向或高度越界")
            b.append(p.fixed([p.M,z+float(elev),p.M,p.M,s,d,-s*math.sin(math.radians(d)),-s*math.cos(math.radians(d)),p.M,p.M]))
        if not b:raise ValueError("无有效测风层")
        yield "wind",site,dt,head("wind",site,dt,float(lat),float(lon),float(elev),len(b)),b
        return
    groups={}
    for i,r in rows_for(text):
        if not set(r).intersection({"t","kelvin","p","pa","s","d","rh"}):raise ValueError("无已识别气象变量，请使用 temp_c、pressure_hpa、rh_pct、speed_ms 等列")
        try:
            dt=time(r["dt"])
            if abs(dt-t)>p.timedelta(minutes=p.WINDOW_MIN):continue
            site=r["site"]
            k=r.get("kind","").lower() or ("tk" if "z" in r and ("p" in r or "pa" in r) else "wind" if "z" in r else "aws")
            if k not in ("aws","tk","wind","mwr"):raise ValueError("kind 应为 aws、tk、wind 或 mwr")
            z=number(r,"z",-500,50000)
            T=number(r,"kelvin",160,340) if r.get("kelvin") else number(r,"t",-110,65)
            if not r.get("kelvin") and T!=p.M:T+=273.15
            P=number(r,"pa",1,111000) if r.get("pa") else number(r,"p",.01,1110)
            if not r.get("pa") and P!=p.M:P*=100
            rh=number(r,"rh",0,100);s=number(r,"s",0,150);d=number(r,"d",0,360)
            if k=="aws" and P!=p.M and P<30000:raise ValueError("站压过低，请检查 Pa/hPa")
            if k=="tk" and z==P==p.M:continue
            if k!="aws" and z==P==p.M:raise ValueError("缺少廓线气压或海拔")
            if k=="wind" and p.M in (d,s):continue
            if p.M in (d,s):s=d=u=v=p.M
            else:u,v=-s*math.sin(math.radians(d)),-s*math.cos(math.radians(d))
            if T==rh==s==p.M and (k!="aws" or P==p.M):continue
            key=(k,site,dt,float(r["lat"]),float(r["lon"]),number(r,"site_elevation",-500,10000,0))
            groups.setdefault(key,[]).append((z,-P,p.fixed([P,z,T,p.M,s,d,u,v,rh,p.M])))
        except Exception as e:raise ValueError(f"第{i}行 {e}") from e
    for (k,site,dt,lat,lon,elev),items in groups.items():
        if k=="aws" and len(items)>1:raise ValueError("同一站点时刻重复地面记录")
        if k=="tk" and len(items)>200:
            items=sorted(items)[::math.ceil(len(items)/200)]
        yield k,site,dt,head(k,site,dt,lat,lon,elev,len(items)),[q[-1] for q in sorted(items)]

def collect(p,t,out):
    best={};rank={};files=[]
    for day in sorted({(t+p.timedelta(minutes=m)).strftime("%Y%m%d") for m in (-p.WINDOW_MIN,0,p.WINDOW_MIN)}):
        for daily in (p.OBS,p.OBS/day[:4]):
            files.extend((0,f) for f in daily.glob(day+".*") if f.is_file())
        for kind in ("AWS","SOUND","WIND","MWR"):
            root=p.OBS/kind
            if not root.exists():continue
            for f in root.rglob("*"):
                if not f.is_file() or f.name.startswith("."):continue
                m=re.search(r"(?<!\d)(\d{14})(?!\d)",f.name)
                if m and kind in ("MWR","WIND") and abs(time(m[1])-t)>p.timedelta(minutes=p.WINDOW_MIN):continue
                relative=str(f.relative_to(root))
                tokens=re.findall(r"(?<!\d)((?:19|20|21)\d{6})(?:\d{6})?(?!\d)",relative)
                if tokens and day not in tokens and not (len(tokens)==2 and tokens[0]<=day<=tokens[1]):continue
                files.append((1,f))
        for folder in (p.OBS/"incoming"/day,p.OBS/"incoming"/day[:4]/day,p.OBS/"incoming"/"all"):
            if folder.is_dir():files.extend((2,f) for f in folder.rglob("*") if f.is_file() and not f.name.startswith("."))
    for priority,path in sorted(set(files)):
        try:
            for k,site,dt,h,b in parse(path,p,t):
                if k=="mwr" and not p.USE_MWR:continue
                key=k,site
                score=(-priority,abs(dt-t),dt)
                if key in rank and rank[key]==score and best[key][1:3]!=(h,b):
                    raise ValueError(f"同类、同站、同一时刻内容冲突，另见 {best[key][3]}")
                if key not in rank or score<rank[key]:
                    rank[key]=score;best[key]=(dt,h,b,path)
        except Exception as exc:raise ValueError(f"{path}: {exc}") from exc
    if not best:raise ValueError(f"{p.OBS} 在 {t} 前后 {p.WINDOW_MIN} 分钟没有可用常规资料")
    audit=[]
    with out.open("w",encoding="ascii",newline="\n") as stream:
        for (k,site),(dt,h,b,path) in sorted(best.items()):
            if k in ("mwr","wind","tk"):
                platform="FM-132 PROFILER" if k=="wind" else "FM-35 TEMP"
                ident="M"+site if k=="mwr" else site
                if k=="mwr":h=h[:80]+("MWR_"+site).ljust(40)+h[120:340]+p.field(p.M)*14
                h=h[:40]+ident.ljust(40)+h[80:120]+platform.ljust(40)+h[160:220]+f"{len(b):10d}"+h[230:279]+"T"+h[280:]
            if len(h)!=620 or not b:raise ValueError(f"{path} 报头或观测层无效")
            print(h,*b,p.fixed([-777777.]*2+[p.M]*8),f"{len(b):7d}{0:7d}{0:7d}",sep="\n",file=stream)
            audit.append([k,site,dt,len(b),str(path)])
    pd.DataFrame(audit,columns=["kind","station","time","levels","source"]).to_csv(out.with_suffix(".sources.csv"),index=False)
    missing={"aws","wind","tk","mwr"}-{k for k,s in best}
    if missing: print("缺少观测类别",sorted(missing))
    print("观测报告数",len(best),out)
