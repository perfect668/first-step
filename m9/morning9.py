"""Build the offline overnight review from published evidence only (stdlib)."""
from pathlib import Path
import json,gzip,csv,io,argparse,hashlib,re
from datetime import datetime
HERE=Path(__file__).resolve().parent
MODES=('stock','fit')
CLIPS=[
 ('m9_00',2475,'正常组 · 四组连续执行','相同初态 m9_00。上排读取真值，下排读取顶视 RGB。每排右侧请求 MPPI。'),
 ('m9_17',2775,'正常组 · 单帧首次抓住','m9_17 是正常组单帧唯一实际夹住的初态，夹指与被面在第 1872 步相交。'),
 ('m9_17_reclose',5420,'正常组 · 重抓慢放','m9_17 的第二次闭合。按执行世界 120 Hz 逐步播放。'),
 ('ab01_first',1815,'开发组 · 首抓三栏慢放','原版、双线拟合和真值定位。三列的闭合判断均使用当前 RGB。末帧定格 3.5 秒。'),
 ('disturb_m9_17',5420,'受扰组 · 四组连续执行','受扰的 m9_17。丁组重抓只绑定一个材料点，随后未完成盖回。'),
 ('s92_0003',2475,'新初态 · 抓住后为何没盖回','同一被边，原版夹空，改版夹住后掀至 19.49%。重抓时视觉误报，末态只盖回 25.64%。'),
 ('disturb_m9_00_edge',2200,'受扰组 · 局部推边','同初态施扰前后的被边。扰动标志没有发送给控制器。'),
 ('m9_00_close',1815,'正常组 · 首抓慢放','闭合时比较真实材料点与即时单帧的判断。'),
 ('m9_00_observation',2510,'正常组 · 视觉误判','将闭环使用的单帧重建与同刻的执行世界对齐。'),
 ('m9_03',5420,'正常组 · m9_03','同一铺放的四组连续实测轨迹。'),
 ('m9_10',5950,'正常组 · m9_10','观察达到目标覆盖后发生的几何相交。'),
 ('disturb_m9_00',2475,'受扰组 · m9_00','受扰条件与正常条件分列。')]
def read(p):return json.loads(p.read_bytes())
def sig(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def case(p,alt=False):
    if alt:
        a=p['row'];geo=p['witness']['geometry']
        b={k.removeprefix('pinch_'):v for k,v in a.items() if k.startswith('pinch_')}
        more=dict(passed=a['passed'],hit=a['first_hit'],network=a['network'],held=a['network_held'],
                  S1=a['S1_pct'],S2=a['S2_pct'],released=a['releases'])
    else:
        b=p['data'];geo=p
        more={}
    points=geo.get('closed',{})
    def samples(name,record):
        if not points:return []
        if points[record]['method']=='vertex':
            v=points[record]['samples_m'][0]
            return [[round(-v[2]*1000,4),round(v[1]*1000,4)]]
        if not b.get(name+'_spans'):return []
        return [[round(b[name+'_depth_'+pos+'_mm'],4),round(b[name+'_y_'+pos+'_mm'],4)]
               for pos in ('minus','plus')]
    return dict(**{k:b.get(k) for k in ['found','closed','edge','adjacent','bound','predicted','track_mid_mm',
            'track_normal_deg','close_tick','hit_ticks','method','est_method','true_ids','est_ids','truth_blocked',
            'true_shallow_mm','true_max_offset_mm','true_margin_mm','close_mid_mm']},
            truth=samples('true','capture'),estimate=samples('est','inferred'),**more)

def collect(root):
    v=root/'revision';d=root/'diagnosis'
    data={'first':{},'again':{},'development':{},'supplement':{}}
    for p in read(d/'branches.json')['rows']:
        r=p['data'];store=data[r['stage']].setdefault(r['key'],{})
        store['stock' if r['mode']=='RGB' else 'fit']=case(p)
    for z in sorted((v/'records').glob('*.json.gz')):
        for row in json.loads(gzip.decompress(z.read_bytes())):
            item=json.loads(row['source'])
            r=item['row'];t=r['test']
            data[t].setdefault(r['key'],{})[r['mode']]=case(item,True)
    stats=read(v/'summary.json');ref=read(d/'branch_summary.json')
    details={}
    for group,items in data.items():
        pairs=[]
        for k in sorted(items):
            if set(items[k])!=set(MODES):continue
            b,f=[items[k][m] for m in MODES]
            change=('empty','up','down','both')[b['bound']*2+f['bound']]
            wrong=any(a['closed'] and a['predicted']!=a['bound'] for a in (b,f))
            mismatch=any(a['bound'] and a['predicted'] and a['true_ids']!=a['est_ids'] for a in (b,f))
            pairs.append(dict(key=k,b=b,f=f,change=change,wrong=wrong,mismatch=mismatch))
        assert len(pairs)==(stats[group]['pairs'] if group in stats else ref['stages'][group]['pairs'])
        details[group]=pairs
    clips=[]
    for name,poster,label,desc in CLIPS:
        path=('diagnosis/media/' if name in ('ab01_first','s92_0003') else 'evidence/media/')+name
        info=read(root/(path+'.json'))
        assert (root/(path+'_'+str(poster)+'.jpg')).is_file()
        assert info['video']['sha256']==sig(root/(path+'.mp4'))
        clips.append(dict(title=label,src=path+'.mp4',poster=path+'_'+str(poster)+'.jpg',desc=desc))
    snap=read(v/'snapshot.json')
    state=read(root/'evidence/summary.json')
    formal=[]
    for t in ('normal','disturb'):
        for g in 'ABCD':
            h=state[t]['groups'][g]
            formal.append([h['stages'][k]['success'] for k in ('first','S1_safe','second','S2_safe','passed')])
    assert all(x[-1]==0 for x in formal)
    stamp=datetime.fromisoformat(snap['now']).strftime('%m 月 %d 日 %H:%M:%S')
    sums={}
    for group in ['development','supplement']:
        a=stats[group]
        sums[group]=dict(n=a['complete'],pairs=a['pairs'],**{m:a['by_mode'][m] for m in MODES},
            gain=len(a['first_gain']),loss=len(a['first_loss']),win=len(a['passed_gain']),fail=len(a['passed_loss']))
    return dict(updated=stamp,clips=clips,formal=formal,summary=sums,details=details)

def html(root=HERE):
    data=collect(root)
    template=(HERE/'morning9.template.html').read_text(encoding='utf8')
    s=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    assert template.count('__NIGHT_DATA__')==1
    return template.replace('__NIGHT_DATA__',s)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    doc=html(a.root).encode()
    f=a.root/'morning.html'
    if not a.check:f.write_bytes(doc)
    assert f.read_bytes()==doc
    print(f,len(doc),'bytes verified')
