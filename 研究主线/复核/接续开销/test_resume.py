"""Resume behavior with isolated read-only fixtures. No access to live answer trees."""
import contextlib
from io import StringIO
import json, hashlib, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import 读


def output(fn,*args):
    s=StringIO()
    with contextlib.redirect_stdout(s):
        fn(*args)
    return s.getvalue()


class Isolated(unittest.TestCase):
    def setUp(self):
        ctx=tempfile.TemporaryDirectory(prefix='o1_fixture_')
        self.addCleanup(ctx.cleanup)
        self.base=Path(ctx.name)
        self.run=self.base/'blind'
        self.run.mkdir()
        self.pair=self.base/'pair'
        self.pair.mkdir()
        for thing in [mock.patch.multiple(读,ROOT=self.base,RUN=self.run,PAIR=self.pair),
                      mock.patch('tempfile.gettempdir',return_value=str(self.base))]:
            thing.start()
            self.addCleanup(thing.stop)

    def put(self,name,x):
        (self.run/name).write_text(json.dumps(x),encoding='utf8')

    def events(self,phase,*events):
        p=self.run/(phase+'运行.jsonl')
        data='\n'.join(json.dumps(dict(utc="2026-12-23T18:14:21Z",**x)) for x in
                        (dict(event="begin",items=16),*events))+'\n'
        p.write_bytes(data.encode())
        return p

    def test_hint(self):
        key=hashlib.sha256(str(self.base).encode()).hexdigest()[:12]
        p=self.base/('o1-'+key+'-progress.json')
        p.write_text(json.dumps({'原表':[os.getpid(),11]}))
        with mock.patch('psutil.Process') as proc:
            inst=proc.return_value
            inst.name.return_value='python.exe'
            inst.cwd.return_value=str(self.run)
            inst.create_time.return_value=12
            self.assertFalse(读.active())
            inst.create_time.return_value=11
            self.assertEqual(读.active(),{'原表'})
            inst.cwd.return_value=str(self.base.parent)
            self.assertFalse(读.active())

    def test_collect(self):
        a=dict(event='collected',item='a',files=1)
        self.events('free',a,a,dict(event='collected',item='b',files=0))
        self.assertIn("1/16",output(读.status))
        self.events('free',dict(event='close',returned=13))
        self.assertIn("13/16",output(读.status))

    def test_pause(self):
        p=self.events('free',dict(event='watch',running=[],pending=1,free_MiB=1800))
        (self.run/'停派记录.md').write_text(
            '# UTC\n2026-12-23 18:14:21 UTC\n'+hashlib.sha256(p.read_bytes()).hexdigest(),encoding='utf8')
        self.assertIn('停派记录',output(读.status))
        self.events('free',dict(event='start',item='paper',attempt=2))
        s=output(读.status)
        self.assertNotIn('停派记录',s)
        self.assertIn('paper #2',s)

    def test_seal_order(self):
        self.events('located')
        for name in ('free收件','located收件','开答前'):
            self.assertIn("禁开答",output(读.status))
            self.put(name+'.json',{})
        self.assertIn("先验两轮封存",output(读.status))
        self.put('原计分.json',{})
        self.assertIn("已计分，勿重开",output(读.status))

    def test_partial_log(self):
        self.events('free').write_bytes(b'{')
        s=output(读.status)
        self.assertIn("重查",s)
        self.assertIn("禁开答",s)

    def test_partial_seal(self):
        self.events('free',dict(event='close',returned=13))
        for name in ('free收件','located收件','开答前'):
            self.put(name+'.json',{})
        (self.run/'located运行.jsonl').write_bytes(b'{')
        report=output(读.status,True)
        self.assertIn('禁开答',report)
        self.assertNotIn('先验两轮封存',report)
        self.assertIn('free 13/16',report)
        self.put('原计分.json',{})
        self.assertIn('勿重开',output(读.status))

    def test_audits_after_grade(self):
        self.events('located',dict(event='close',returned=16))
        for name in ('free收件','located收件','开答前','原计分'):
            self.put(name+'.json',{})
        for name in ('独立复算','开答后短引复查','缺交诊断'):
            self.assertIn(name,output(读.status,True))
            self.put(name+'.json',{})
            self.assertNotIn(name,output(读.status,True))
        self.assertNotIn('待核',output(读.status))
        self.assertIn('勿重开',output(读.status))

    def test_old_pins(self):
        log=['# UTC','## 01','! cutoff','dsh 咨询状态｜date｜3/3','x','## 02','y',
             '## 03','discard','a','## 04','b','## 05','! caps','c','d']
        self.assertEqual(读.recent_log(log),
                         ['…研究日志.md','## 01','! cutoff','## 03','a','## 04','b','## 05','! caps','c','d'])
        self.assertEqual(读.advice(log),'dsh 3/3 STOP')
        self.assertEqual(读.recent_log(['## 01','a','! cutoff','b']),['## 01','a','! cutoff','b'])

    def test_rollover(self):
        old=['dsh 咨询状态｜2026-12-23｜3/3','## A','! a check','old','## B','! b try']
        (self.base/'研究日志至20261223.md').write_text('\n'.join(old),encoding='utf8')
        log=['# UTC [archive](研究日志至20261223.md)',*读.carry(old)]
        self.assertNotIn('old',log)
        self.assertIn('STOP',读.advice(log))
        读.check_carry(log)
        with self.assertRaises(ValueError):读.check_carry(log[:-1])
        读.check_carry(log[:-1]+['# done b'])
        with self.assertRaises(ValueError):读.check_carry([log[0],old[0].replace('3/3','0/3'),*log[2:]])
        with self.assertRaises(ValueError):读.carry(['! pending'])

    def test_new_job_reappears(self):
        (self.pair/'拆票复算程序1').mkdir()
        (self.pair/'拆票复算程序2').mkdir()
        with mock.patch.object(读,'closed_audits',return_value={'拆票复算程序1'}):
            default=output(读.status,True)
            self.assertNotIn("程序1",default)
            self.assertIn("程序2",default)
            self.assertIn("程序1",output(读.status))

    def test_advice(self):
        log=['dsh 咨询状态｜2026-12-23｜0/3 可用']
        self.assertEqual(读.advice(log),'dsh 0/3')
        log+=['dsh 咨询状态｜日期｜待查 1/3｜复述｜3/3｜禁咨询','2/3']
        self.assertEqual(读.advice(log),'dsh 3/3 STOP')
        log+=['dsh 咨询状态｜次数缺失']
        self.assertIn('待核',读.advice(log))

    def test_release_changes(self):
        for phase,count in [('free',13),('located',16)]:
            self.events(phase,dict(event='close',returned=count))
        for f in ('free收件','located收件','开答前','原计分'):
            self.put(f+'.json',{})
        self.assertIn('待核',output(读.status,True))
        with mock.patch.object(读,'scored_release',return_value=True):
            self.assertEqual(output(读.status,True),'原表已核，勿重开\n')
            self.assertIn('free',output(读.status))
            self.events('located',dict(event='start',item='more',attempt=1))
            self.assertIn('more',output(读.status,True))

    def test_single_output(self):
        job=self.pair/'同词换位程序2'
        job.mkdir()
        self.assertIn('无回执',output(读.status,True))
        (job/'run.json').write_text('{"exit":0,"outputs":{"a":"x"}}')
        (job/'output').mkdir()
        p=job/'output'/'receipt.json'
        p.write_text('{"exit":0,"output":"y"}')
        self.assertIn('run0×1 待核',output(读.status,True))
        pins={str(p.relative_to(self.pair)):hashlib.sha256(p.read_bytes()).hexdigest()}
        with mock.patch.dict(读.CODE_RELEASES,{job.name:pins}):
            self.assertNotIn(job.name,output(读.status,True))
            self.assertIn(job.name,output(读.status))
            p.write_text('{"exit":0,"output":"z"}')
            self.assertIn('记录变化',output(读.status,True))
            p.unlink()
            self.assertIn(job.name,output(读.status,True))

    def test_shared_pin_scope(self):
        f=self.pair/'shared.json'
        f.write_bytes(b'old')
        a=hashlib.sha256(b'old').hexdigest()
        good={f.name:a}
        bad={f.name:hashlib.sha256(b'bad').hexdigest()}
        seen={}
        with mock.patch.object(hashlib,'file_digest',wraps=hashlib.file_digest) as digest:
            self.assertFalse(读.same_files(self.pair,bad,seen))
            self.assertTrue(读.same_files(self.pair,good,seen))
            self.assertTrue(读.same_files(self.pair,good,seen))
            self.assertEqual(digest.call_count,2)
            self.assertFalse(读.same_files(self.pair,bad,seen))
            self.assertEqual(digest.call_count,3)
            f.write_bytes(b'changed length')
            self.assertFalse(读.same_files(self.pair,good,seen))
            f.unlink()
            self.assertFalse(读.same_files(self.pair,good,seen))

    def test_shared_pin_reloaded_on_resume(self):
        a,b='甲程序8','乙程序9'
        f=self.pair/'shared.json'
        f.write_bytes(b'old')
        before=f.stat()
        pins={f.name:hashlib.sha256(b'old').hexdigest()}
        for n in (a,b):
            (self.pair/n).mkdir()
            (self.pair/n/'run.json').write_bytes(b'{"exit":0,"outputs":{}}')
        with mock.patch.dict(读.CODE_RELEASES,{a:pins,b:pins},clear=True), \
             mock.patch.object(hashlib,'file_digest',wraps=hashlib.file_digest) as digest:
            first=output(读.status,True)
            self.assertNotIn(a,first)
            self.assertNotIn(b,first)
            self.assertEqual(digest.call_count,1)
            f.write_bytes(b'new')
            os.utime(f,ns=(before.st_atime_ns,before.st_mtime_ns))
            second=output(读.status,True)
            for name in (a,b):
                self.assertIn(name+' 0件 exit0 记录变化',second)

    def test_write_during_digest(self):
        f=self.pair/'moving.json'
        f.write_bytes(b'first')
        pins={f.name:hashlib.sha256(b'first').hexdigest()}
        seen={}
        digest=hashlib.file_digest
        def change(stream,mode):
            result=digest(stream,mode)
            with f.open('ab')as w:w.write(b'more')
            return result
        with mock.patch.object(hashlib,'file_digest',side_effect=change):
            self.assertFalse(读.same_files(self.pair,pins,seen))
        self.assertEqual(seen,{})

    def test_unlisted_job(self):
        job=self.pair/'新作业'
        job.mkdir()
        with mock.patch.object(读,'active',return_value={job.name,'等待派发'}):
            s=output(读.status,True)
            self.assertIn('新作业 运行中',s)
            self.assertIn('等待派发 等内存',s)
        # Finished job without any registered prefix or live hint.
        (job/'output').mkdir()
        (job/'run.json').write_text('{"exit":0,"outputs":{"src":"1"}}')
        (job/'output'/'receipt.json').write_text('{"exit":0,"outputs":{"a":"1","b":"2"}}')
        self.assertIn('新作业 1件 exit0 → run0×2 待核',output(读.status,True))

    def test_changed_multi(self):
        folder=self.pair/'拆票复算程序1'
        (folder/'output').mkdir(parents=True)
        (folder/'run.json').write_text('{"exit":0,"outputs":{"src":"1"}}')
        (folder/'output'/'receipt.json').write_text('{"exit":0,"outputs":{"a":"1"}}')
        self.assertIn('run0×1 记录变化',output(读.status,True))
        (self.pair/'分组与配对复核.json').write_text('{}')
        self.assertIn('统一排名程序1 缺目录',output(读.status,True))

    def test_unknown_code_job(self):
        folder=self.pair/'新试验程序9'
        folder.mkdir()
        self.assertIn('新试验程序9 无回执',output(读.status,True))
        (folder/'run.json').write_text('{')
        self.assertIn('新试验程序9 回执待核',output(读.status,True))

    def test_metadata_only(self):
        job=self.pair/'新作业'
        job.mkdir()
        p=job/'run.json'
        p.write_text('{"exit":1,"outputs":{},"aborted":"memory"}')
        self.assertIn('新作业 0件 memory 待核',output(读.status,True))
        p.unlink()
        (job/'start.json').write_text('{}')
        self.assertIn('新作业 无回执',output(读.status,True))
        (job/'output').mkdir()
        (job/'output'/'receipt.json').write_text('{}')
        self.assertIn('有执行回执，缺派发回执',output(读.status,True))
        with mock.patch.object(读,'active',return_value={'原表'}):
            self.assertIn('原表进程活跃',output(读.status,True))

    def test_pending_last_event(self):
        lines=['## A','! 36,78 wait','! a check','! a again','## B','# done 36,78','# done a']
        state='dsh 咨询状态｜日期｜2/3'
        self.assertEqual(读.recent_log(lines),[])
        self.assertEqual(读.carry([state,*lines]),[state])
        self.assertEqual(读.carry([state,*lines,'! a new']),[state,'## B','! a new'])
        with self.assertRaises(ValueError):读.pending(['# done '])
        (self.base/'研究日志至20261223.md').write_text('\n'.join([state,*lines]),encoding='utf8')
        读.check_carry(['# UTC [archive](研究日志至20261223.md)',state])

    def test_default_stops_on_bad_rollover(self):
        state='dsh 咨询状态｜日期｜3/3'
        (self.base/'研究日志至20261223.md').write_text(state+'\n! a check',encoding='utf8')
        for broken in ['',state,state.replace('3/3','0/3')+'\n! a check']:
            (self.base/'研究日志.md').write_text('# UTC [archive](研究日志至20261223.md)\n'+broken,encoding='utf8')
            with mock.patch.object(读,'active',return_value={'原表'}):
                msg=output(读.summary)
                self.assertIn('禁咨询、勿重派',msg)
                self.assertIn('原表进程活跃',msg)
                self.assertNotIn('dsh 0/3',msg)

    def test_completed_release_mismatch(self):
        for phase,n in (('located',16),('free',13)):
            self.events(phase,dict(event='close',returned=n))
        for f in ('free收件','located收件','开答前','原计分','独立复算','开答后短引复查','缺交诊断'):
            self.put(f+'.json',{})
        self.assertIn('已计分，勿重开 记录变化，复核',output(读.status,True))

    def test_altered_manifest(self):
        p=self.base/'release.json'
        p.write_bytes(b'{"new":{}}')
        with mock.patch.object(读,'RELEASE_FILE',p):
            self.assertFalse(读.releases())
            self.assertIn('程序清单待核，勿重派',output(读.status,True))
            with self.assertRaisesRegex(ValueError,'程序清单'):读.verify()
        with mock.patch.object(读,'HISTORY_FILE',p):
            self.assertIn('历史收件清单待核',output(读.status,True))
            with self.assertRaisesRegex(ValueError,'历史收件'):读.verify()
        with mock.patch.object(读,'LOCAL_FILE',p):
            with self.assertRaisesRegex(ValueError,'本地核验'):读.verify()

    def test_archived_dispatch_changed(self):
        name='归档样例'
        job=self.pair/name
        job.mkdir()
        p=job/'run.json'
        p.write_bytes(b'{"exit":0,"outputs":{}}')
        first=hashlib.sha256(p.read_bytes()).hexdigest()
        with mock.patch.dict(读.OLD_RECEIPTS,{name:{name+'/run.json':first}}):
            self.assertNotIn(name,output(读.status,True))
            (job/'start.json').write_text('{}')
            self.assertIn(name,output(读.status,True))
            (job/'start.json').unlink()
            p.write_text('{"exit":1,"outputs":{},"aborted":"memory"}')
            self.assertIn(name+' 历史收件变化',output(读.status,True))

    def test_run_explicit_archive(self):
        old=self.pair/'归档'
        old.mkdir()
        (old/'run.json').write_bytes(b'{}')
        pending=self.pair/'收件程序2'
        pending.mkdir()
        pins={'归档/run.json':hashlib.sha256(b'{}').hexdigest()}
        with mock.patch.dict(读.OLD_RECEIPTS,{'归档':pins}):
            short=output(读.main,['run'])
            long=output(读.main,['run','all'])
            self.assertNotIn('归档 历史收件',short)
            self.assertIn('归档 历史收件',long)
            self.assertIn('收件程序2 无回执',short)
            self.assertIn('收件程序2 无回执',long)

    def test_cross_project_task(self):
        prev='研究日志至20261223.md'
        status='dsh 咨询状态｜日期｜2/3'
        (self.base/prev).write_text(status+'\n! tiger',encoding='utf8')
        log=self.base/'研究日志.md'
        head=f'# UTC [archive]({prev})\n{status}\n'
        log.write_text(head+'! tiger in flight\n# done tiger 结清\n! other returned',encoding='utf8')
        for args in (['run'],['run','all']):
            text=output(读.main,args)
            self.assertIn('! other returned',text)
            self.assertNotIn('tiger',text)
            self.assertNotIn('勿重派',text)
        log.write_text(head+'! other returned',encoding='utf8')
        self.assertIn('勿重派',output(读.main,['run']))

    def test_parse_matches_action_not_literal(self):
        for suffix in ('',' 结清'):
            items=['! tiger pending','# done tiger'+suffix]
            self.assertEqual(读.pending(items),{'tiger':None})
            self.assertEqual(读.recent_log(items),[])
        self.assertIn('! tiger pending',读.recent_log(['! tiger pending','# done tigers']))

    def test_close_without_done_cannot_pass_resume(self):
        state='dsh 咨询状态｜日期｜0/3'
        prev='研究日志至20261223.md'
        (self.base/prev).write_text(state+'\n! reed4',encoding='utf8')
        log=['# UTC [archive]('+prev+')',state,'! reed4','! reed40']
        for suffix in ('# reed4','# done','# done   '):
            with self.assertRaises(ValueError):读.check_carry([*log,suffix])
        读.check_carry([*log,'# done reed4','! reed4'])
        self.assertEqual(set(k for k,v in 读.pending([*log,'# done reed4']).items()if v),{'reed40'})

    def test_brief_anchors(self):
        keys={'01','02','03'}
        path=self.base/'brief.md'
        path.write_text('Check (01,02–03). Details (01, at 9613e9 421-427).',encoding='utf8')
        读.check_refs(path,keys)
        for line in ('(01,02–04)','(03-01)','(04, at 9613e9 421-427)'):
            path.write_text(line,encoding='utf8')
            with self.assertRaises(ValueError):读.check_refs(path,keys)


class Public(unittest.TestCase):
    def test_numbered_section(self):
        import re
        count=0
        for name in 读.PACKET:
            path=读.reference_pairs()[name][1]
            lines=读.lines(path)
            heads=[i for i,row in enumerate(lines) if re.match(r'^#{1,6}\s',row)]
            for i,j in zip(heads,heads[1:]+[len(lines)]):
                key=lines[i].split()[1]
                if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)*',key):
                    continue
                count+=1
                out=output(读.main,[name+'§'+key])
                self.assertEqual(out.split('\n',1)[1],'\n'.join(lines[i:j]).rstrip()+'\n')
        self.assertEqual(count,177)
        self.assertIn('468-477',output(读.main,['ops§4.69']))
        self.assertIn('opencode-free',output(读.main,['ops.1']))
        self.assertNotIn('历史节',output(读.main,['ops.1']))

    def test_missing_section(self):
        for q in ('ops§4.690','ops§4.6.*','log§2','../ops§4','def§'):
            with self.assertRaises(SystemExit):
                output(读.main,[q])
        with mock.patch.object(读,'same_files',return_value=False):
            with self.assertRaisesRegex(ValueError,'详稿变化'):
                output(读.main,['ops§4.69'])

    def test_missing_verified_job(self):
        actual=读.same_files
        for pins in (读.CODE_RELEASES,读.OLD_RECEIPTS):
            job,files=next(iter(pins.items()))
            def one_missing(base,expected):
                return expected!=files and actual(base,expected)
            with mock.patch.object(读,'same_files',side_effect=one_missing):
                with self.assertRaisesRegex(ValueError,'已核文件变化 '+job):
                    读.verify()

    def test_topics_with_evidence(self):
        selected=output(读.main,['token','01','129','原'])
        self.assertEqual(selected,output(读.main,['增量','def.2'])+output(读.main,['01','129','原']))
        self.assertEqual(output(读.main,['129','01','def.2','129','原']),
                         output(读.main,['def.2'])+output(读.main,['129','01','原']))
        self.assertEqual(output(读.main,['all','def','144–146']),output(读.main,['all'])+output(读.main,['144-146']))
        self.assertIn('历史→146已结',output(读.main,['36','test.1']))
        for bad in (['token','原'],['token','999','原'],['01','missing'],['01','ops.99']):
            with self.assertRaises(SystemExit):
                output(读.main,bad)

    def test_no_partial_packet_on_changed_source(self):
        buf=StringIO()
        original=读.source
        def stop(path,span,digest,parts=False):
            if span=='173-175,181-183':
                raise ValueError('原段变化')
            return original(path,span,digest,parts)
        with mock.patch.object(读,'source',stop),contextlib.redirect_stdout(buf):
            with self.assertRaisesRegex(ValueError,'原段变化'):
                读.main(['增量','01','129'])
        self.assertEqual(buf.getvalue(),'')

    def test_mixed_packet(self):
        packet=output(读.main,['all'])
        self.assertEqual(packet,output(读.main,['def','ops','test','lit']))
        self.assertIn('SCITAB',packet)
        self.assertIn('output instance',packet)
        self.assertIn('provider=opencode-free',packet)
        self.assertIn('denominator',packet)
        self.assertNotIn('Latest scope',packet)
        self.assertNotIn('原表已核',packet)

    def test_one_pass_bilingual_menu(self):
        self.assertEqual(output(读.main,['token','归因','depth','def.2','预算','scoring']),
                         output(读.main,['def.2-4','test.2-3']))
        self.assertEqual(output(读.main,['dsh','advice','盲测']),output(读.main,['ops']))
        self.assertIn('test.1 leakage',output(读.main,['map']))
        self.assertIn('ops.1 dispatch',output(读.main,['map']))
        self.assertEqual(output(读.main,['def','def.1-8']),output(读.main,['def.1-8']))
        self.assertIn('output instance',output(读.main,['后用']))
        self.assertIn('144',output(读.main,['首报']))
        self.assertIn('inclusion',output(读.main,['重构','conflicts']))
        self.assertNotIn('# 详',output(读.main,['lit']))
        with self.assertRaises(SystemExit):
            output(读.main,['token','wrongnote'])

    def test_history_at_every_entry(self):
        for num,rid,tag in [('36','6fdb0d','历史→146已结'),('78','1fbfb2','历史→146已结'),('79','94f9b3','历史→126已结')]:
            for args in ([num],['at',rid],['at',rid,'1']):
                self.assertIn(tag,output(读.main,args))
        self.assertIn('历史→146已结',output(读.main,['find','停派记录']))
        self.assertIn('旧→AGENTS',output(读.main,['at','21b744']))
        self.assertNotIn('旧→',output(读.main,['at','a608fb']))

    def test_major_sections_not_hidden(self):
        theory=output(读.main,['at','dc7c64'])
        for n in [156,362,553]:
            self.assertIn('\n'+str(n)+' ',theory)
        self.assertIn('\n421 ',output(读.main,['at','9613e9']))
        self.assertLessEqual(len(theory.splitlines()),11)

    def test_auxiliary_entry(self):
        s=output(读.main,['find','natshare_notes']).splitlines()
        rid=next(x.split()[0] for x in s if 'aux/natshare_notes ' in x)
        self.assertIn('natshare_notes.md',output(读.main,['at',rid,'1']))
        self.assertIn('Share identical',output(读.main,['停读']))
        self.assertEqual(output(读.main,['停读']),output(读.main,['def.6']))

    def test_compact_intents(self):
        for query,selector,key in [('信息增量 ToKen','def.2','inclusion-minimal'),
                                   ('深度','def.4','W_'),('咨询','ops.2','3'),
                                   ('路由','ops.1','deepseek-v4.1-flash'),
                                   ('F1','test.3','denominator'),('重构','def.5','AND/OR')]:
            text=output(读.main,[query])
            self.assertEqual(text,output(读.main,[selector]))
            self.assertIn(key,text)
        self.assertIn('广度',output(读.main,['kw','广度']))
        self.assertNotEqual(output(读.main,['kw','广度']),output(读.main,['广度']))

    def test_paging_all_pins(self):
        term='读'
        ids={r[0] for r in 读.index() if term in ' '.join((r[1],r[3].stem,r[4]))}
        visited=[]
        for page in range(1,1+(len(ids)+5)//6):
            records=output(读.main,['kw',term,str(page)]).splitlines()
            found=[s.split()[0]for s in records if s.split()[0].isdigit()]
            self.assertTrue(0<len(found)<=6)
            visited+=found
        self.assertEqual(set(visited),ids)
        self.assertEqual(len(visited),len(ids))
        self.assertEqual(output(读.main,[term]),output(读.main,['kw',term]))
        for bad in ('0','-1','1/2','一','999'):
            with self.assertRaises(SystemExit):
                output(读.main,['kw',term,bad])

    def test_route_name_and_effort(self):
        rule=' '.join(读.lines(读.ROOT/'AGENTS.md'))
        self.assertIn('model=GPT-Luna',rule)
        self.assertIn('effort=max',rule)
        self.assertIn('fork_turns=none',rule)
        route=output(读.main,['ops.1'])
        self.assertIn('https://opencode.ai/inference/go/v1',route)
        self.assertIn('deepseek-v4.1-flash',route)
        self.assertIn('dsh',rule)
        self.assertIn('ops',rule)

    def test_empty_page(self):
        self.assertEqual(output(读.main,['kw','xxzz098xyz']),'∅\n')
        with self.assertRaises(SystemExit):output(读.main,['kw',' '])
        with mock.patch.object(读,'find')as search:
            output(读.main,['xxzz098xyz'])
            search.assert_called_once_with('xxzz098xyz')

    def test_copy_ranges(self):
        for dash in '–—−‑‒－':
            self.assertEqual(output(读.main,['144'+dash+'147']),output(读.main,['144-147']))
            self.assertEqual(output(读.main,['def.1'+dash+'2']),output(读.main,['def.1-2']))
        with self.assertRaisesRegex(SystemExit,'find'):
            读.main(['999'])
        with mock.patch.object(读,'find') as find:
            读.main(['find','144–147'])
            find.assert_called_once_with('144–147',1)
        with mock.patch.object(读,'lookup') as lookup:
            读.main(['kw','144–147'])
            lookup.assert_called_once_with('144–147',1)

    def test_targeted_notes(self):
        part=output(读.main,['def.2'])
        self.assertIn('inclusion-minimal',part)
        self.assertIn('暂停',part)
        self.assertNotIn('linear extensions',part)
        self.assertEqual(output(读.main,['def.1-2','def.2']),output(读.main,['def.1'])+part)
        self.assertIn('3',output(读.main,['ops.2']))
        self.assertIn('denominator',output(读.main,['test.3']))
        for selector in ['def.0','ops.3-1','lit.99','test.1.2']:
            with self.assertRaises(SystemExit):
                output(读.main,[selector])

    def test_archived_cutoffs(self):
        for k in ('36','78'):
            self.assertIn('历史→146',output(读.main,[k]))
        self.assertIn('勿重开',output(读.main,['146']))

    def test_no_answer_paths(self):
        def guard(event,args):
            if event in ('open','os.listdir','os.scandir','os.stat') and args:
                if '提交' in str(args[0]).replace('\\','/').split('/'):
                    raise AssertionError('answer tree')
        sys.addaudithook(guard)
        self.assertIn('OK',output(读.verify))
        self.assertNotIn('提交',output(读.main,['119-127']))
        self.assertIn('图13',output(读.main,['122','原']))
        self.assertIn('读点',output(读.main,['读点']))
        output(读.main,['2026'])
        with self.assertRaises(SystemExit):
            读.main(['at','../../提交'])
        with self.assertRaises(SystemExit):
            读.main(['0-999'])

    def test_overlap(self):
        anchor=output(读.main,['141','原'])
        old=output(读.main,['142','原'])
        both=output(读.main,['142','141-143','原'])
        for line in anchor.splitlines()[2:]:
            if line and line!='…':
                self.assertIn(line,both)
        self.assertEqual(both.count('固定为 Basic scenario'),1)
        self.assertEqual(both.count('三格预测 7-19'),1)
        self.assertIn('21-25',both)
        self.assertLess(len(both),len(anchor+old+output(读.main,['143','原'])))
        self.assertIn('联合可证',output(读.main,['01','142','原']))

    def test_literal_ellipsis(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'doc.md'
            f.write_text('a\n…\nc\nd\ne',encoding='utf8')
            key=hashlib.sha256('a\n…\nc\n…\ne'.encode()).hexdigest()[:20]
            self.assertEqual(读.source(f,'1-3,5-5',key,parts=True),['a\n…\nc','e'])

    def test_changed_source(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'doc.md'
            f.write_text('A\nB\nC',encoding='utf8')
            key=hashlib.sha256(b'B').hexdigest()[:20]
            self.assertEqual(读.source(f,'2-2',key),'B')
            f.write_text('A\nX\nC',encoding='utf8')
            with self.assertRaises(ValueError):
                读.source(f,'2-2',key)


if __name__=='__main__':
    unittest.main()
