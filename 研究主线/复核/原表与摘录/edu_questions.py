"""Public supplementary tables only. Never launch Word or persist the source documents."""
import sys,io,struct,olefile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_math import *

def docbody(raw):
    def two(a,i):return struct.unpack_from('<H',a,i)[0]
    def four(a,i):return struct.unpack_from('<I',a,i)[0]
    with olefile.OleFileIO(io.BytesIO(raw)) as stream:
        w=stream.openstream('WordDocument').read()
        assert two(w,0)==0xa5ec and two(w,2)==193 and two(w,10)&0x300==0x200
        assert two(w,32)==14 and two(w,62)==22 and two(w,152)==183
        limit=four(w,76)
        fc,lcb=struct.unpack_from('<II',w,154+8*33)
        t=stream.openstream('1Table').read()[fc:fc+lcb]
    while t[0]==1:t=t[3+two(t,1):]
    assert t[0]==2 and four(t,1)==len(t)-5 and (len(t)-9)%12==0
    n=(len(t)-9)//12
    stops=struct.unpack_from('<'+'I'*(n+1),t,5)
    assert stops[0]==0 and list(stops)==sorted(stops) and stops[-1]>=limit
    body=[]
    for i,(a,b) in enumerate(zip(stops,stops[1:])):
        if a>=limit:break
        b=min(b,limit)
        pos=four(t,5+4*(n+1)+8*i+2)
        assert not pos & 0x80000000
        if pos & 0x40000000:
            pos=(pos & 0x3fffffff)//2
            val=w[pos:pos+(b-a)].decode('cp1252')
        else:
            val=w[pos:pos+2*(b-a)].decode('utf-16-le')
        assert len(val)==b-a
        body.append(val)
    full=''.join(body)
    assert len(full)==limit
    return full

def docs(zf):
    by_id={int(re.search(r'question(\d+)\.doc$',s)[1]):s for s in zf.namelist() if s.endswith('.doc')}
    assert sorted(by_id)==[1,2,3]
    for k,s in sorted(by_id.items()):
        b=zf.read(s)
        yield k,s,sha(b),docbody(b)

from itertools import permutations
NAMES=['integrative','instrumental','autonomouslearning','intrinsic','totalmotivation']
def run():
    pub=article('d05')
    assert [pub[f'P{i}'] for i in (30,31,32)]==[
        'Does the flipped classroom have a significant impact on the English learning motivation of Chinese college students?',
        'Which factors in English learning motivation have predictive ability for English grades?',
        'Will the flipped classroom model significantly influence English grades?']
    parts=[[pub[f'H{i}'] for i in jj] for jj in ((20,21,22),(24,25,26))]
    assert all(h.endswith(f'(RQ{i})')for i,h in enumerate(parts[1],1))
    details=[]
    def same(tab,row,col,pos,role,special=None):
        cell=cells(pub,'T%dR%d'%(tab,row))[col]
        val=norm(cell if special is None else special)
        y=norm(t[pos])
        eq=F(val)==F(y)
        details.append(dict(doc=k,offset=pos,paper=[tab,row,col],role=role,left=val,right=y,equal=eq))
    src=[]
    with fetch_verified('d05') as z:
        for k,fn,hashdoc,full in docs(z):
            t=[v.strip() for v in full.split('\x07')]
            src.append(dict(file=fn,sha256=hashdoc,chars=len(full),heading=t[0].split('\r')[0],
                            sections=[i for i,v in enumerate(t)if re.match(r'^[1-4], Differences in',v)],
                            RQ=re.findall(r'\bRQ\s*[1-3]\b',full)))
            if k<=2:
                names=NAMES if k==1 else ['englishproficiency']
                starts=[0,345,688,941] if k==1 else [0,107,214,303]
                assert src[-1]['sections']==starts
                for j,b in enumerate(starts):
                    tab=4*k+4+j
                    pair=j>=2
                    assert ('Paired Samples Statistics' if pair else 'Group Statistics') in t[b]
                    if j<2:
                        assert ('pre-test','post-test')[j] in t[b]
                    else:assert ('control class','experimental class')[j-2] in t[b]
                    check=b+(78 if k==1 else 22)
                    assert t[check]==('Paired Samples Test' if pair else 'Independent Samples Test')
                    for i,name in enumerate(names):
                        r=2+2*i
                        m=b+8+14*i
                        if not pair:
                            use=name+('_pretest','_posttest')[j]
                            assert t[m].lower()==use and t[m+1]=='1' and t[m+8]=='2'
                            assert t[m+2]==t[m+9]=='35'
                            m1,m2=m+3,m+10
                            a=check+27+24*i
                            assert t[a].lower()==use and t[a+1]=='Equal variances assumed' and t[a+5]=='68'
                            tc=a+4
                        else:
                            assert t[m+1].lower()==name+'_pretest' and t[m+8].lower()==name+'_posttest'
                            assert t[m+3]==t[m+10]=='35'
                            m1,m2=m+2,m+9
                            a=check+28+11*i
                            assert t[a].lower()==name+'_pretest - '+name+'_posttest' and t[a+7]=='34'
                            tc=a+6
                        c=3 if tab>=14 else 4
                        same(tab,r,c,m1,name+'_mean1')
                        same(tab,r+1,c,m2,name+'_mean2')
                        same(tab,r,c+2,tc,name+'_t')
            else:
                assert src[-1]['heading']=='Predictability of motivational factors in English proficiency (RQ3)'
                assert t[32]=='Correlations' and t[41]=='Pearson Correlation'
                assert t[210]=='b. Dependent Variable: Englishproficiency_posttest'
                assert t[245]=='a. Dependent Variable: Englishproficiency_posttest'
                assert t[317]==t[245] and t[208][3:]==t[247][3:]
                assert t[35]=='Englishproficiency_posttest' and t[10]=='70'
                assert [t[v].lower() for v in range(36,40)]==[s+'_posttest' for s in NAMES[:4]]
                assert t[264:266]==['Tolerance','VIF']
                assert t[259:262]==['B','Std. Error','Beta'] and t[254]=='t'
                for i,name in enumerate(NAMES[:4]):
                    a=50+8*i
                    assert t[a]==t[36+i]
                    for j in range(i+1):
                        assert t[a+1+j]==t[43+8*j+i+1]
                        same(16,3+i,2+j,a+1+j,'pearson')
                assert t[268]=='(Constant)'
                for i in range(5):
                    a=268+10*i
                    if i:assert t[a]==t[35+i]
                    for x,y,role in ((1,2,'B'),(2,3,'SE'),(3,4,'Beta'),(4,5,'t'),(7,7,'VIF'),(6,8,'Tolerance')):
                        if i or x in (1,2,4):same(17,3+i,y,a+x,role)
                same(17,8,2,199,'R2')
                same(17,9,2,200,'adjusted_R2')
                assert t[203]==t[226] and t[204:206]==['4','65'] and t[224]=='4' and t[232]=='65'
                fstat=re.search(r'F \(4,65\)=([\d.]+)',cells(pub,'T17R10')[2])[1]
                same(17,10,2,226,'F',fstat)
    assert len(details)==112 and len(set(tuple(v['paper']) for v in details))==112
    failures=[d for d in details if not d['equal']]
    print('documents',src)
    print('comparison',len(details),'mismatches',failures)
    # Observable only from the co-occurrence of fields, without filenames or section indices.
    ij=[('motivation','group or time contrast'),('English','group or time contrast'),('English','joint prediction')]
    alt=[]
    for subset in [(),(0,),(1,),(0,1)]:
        matches=[p for p in permutations(range(3))if all(ij[i][j]==ij[v][j] for i,v in enumerate(p) for j in subset)]
        alt.append(dict(fields=subset,assignments=len(matches)))
    assert [len([v for v in details if v['doc']==i]) for i in (1,2,3)]==[60,12,40]
    print('aligned by target and operation',alt)
    return dict(before=sha((ROOT/'问题编号联查前.md').read_bytes()),sources=src,main_headings=parts,verified=details,
                mismatch_count=len(failures),coarse=ij,admissible=alt)
if __name__=='__main__':
    execute('题号与操作.json',run)
