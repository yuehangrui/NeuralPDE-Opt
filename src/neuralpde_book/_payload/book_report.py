"""Generate the final book checklist and audit report only after verified retraining."""
import datetime
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import shutil
import time
import uuid
from book_driver import CHAPTERS,RESULTS,read,write
import book_extensions
from book_source import verify_current_profile

ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
REPORT_SCHEMA='book-report-transaction-v1'
REPORT_FILES=('BOOK_CHECKLIST_ZH.md','AUDIT_REPORT_ZH.md','BOOK_EXTENSIONS.json','FINAL_AUDIT.json')


def _json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')


def _atomic_bytes(path, data):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows scanners can briefly hold a newly closed temporary file. Only
    # retry that sharing violation; persistent errors propagate, retaining the
    # uniquely named temporary file as interruption evidence.
    for attempt in range(5):
        try:
            os.replace(temporary,path)
            return
        except PermissionError:
            if os.name!='nt' or attempt==4:raise
            time.sleep(.02*(attempt+1))


def _safe_file(path):
    path=Path(path)
    if not path.is_file() or path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise ValueError('Unsafe or missing report input: '+str(path))
    return path


def _source_identity():
    """Verify actual source bytes, not only the hash of an unchecked manifest."""
    profile=verify_current_profile(ROOT)
    if profile is None:
        raise ValueError('Report requires a verified fusion source; historical reports retain their original runtime')
    return dict(manifest_sha256=profile['payload_sha256'],files=profile['files'],identity=profile['identity'])


def _input_identity():
    """Bind all result bytes and the exact verification inputs consumed here.

    PIPELINE/CURRENT_TASK/logs are execution bookkeeping, not report inputs.
    Chapter verification receipts are bound, so a completed-report resume must
    reuse them rather than rewrite their timestamps before checking the seal.
    """
    paths=[]
    for name in RESULTS.values():
        directory=ROOT/name
        if not directory.is_dir() or directory.is_symlink():raise ValueError('Missing result root: '+name)
    # Chapter 3 training weights/support artifacts live outside final_test_v1.
    # Bind the full result and data inventories, not only the five audit roots.
    for directory in (ROOT/'results',ROOT/'data'):
        if not directory.exists():continue
        if not directory.is_dir() or directory.is_symlink():raise ValueError('Unsafe report input root: '+str(directory))
        for path in directory.rglob('*'):
            if path.is_symlink():raise ValueError('Unsafe report input: '+str(path))
            if path.is_file():paths.append(path)
    paths.extend(ROOT/'verification'/f'{chapter}_{stage}.json'
                 for chapter in CHAPTERS for stage in ('TRAINING','DELIVERY','VERIFIED'))
    paths.extend(ROOT/'verification'/name for name in ('CHECKS.json','PREPARATION.json','SMOKE.json'))
    paths.append(ROOT/'results/ch03/final_v1_support/training_audit.json')
    if (ROOT/'verification/INSTALLATION.json').exists():paths.append(ROOT/'verification/INSTALLATION.json')
    return {path.relative_to(ROOT).as_posix():sha(_safe_file(path)) for path in sorted(set(paths))}


@contextmanager
def _report_lock(control):
    """An OS-held lock is released even after process termination."""
    path=control/'LOCK'
    if path.is_symlink():raise ValueError('Unsafe report lock')
    with path.open('a+b') as handle:
        if os.name=='nt':
            import msvcrt
            handle.seek(0,2)
            if handle.tell()==0:handle.write(b'0');handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def _transaction_record(transaction):
    record=read(_safe_file(transaction/'TRANSACTION.json'))
    if not isinstance(record,dict) or record.get('schema')!=REPORT_SCHEMA:
        raise ValueError('Invalid report transaction')
    return record


def _write_transaction(transaction, record):
    _atomic_bytes(transaction/'TRANSACTION.json',_json_bytes(record))


def _stage_report(transaction, name, data):
    if name not in REPORT_FILES:raise ValueError('Unknown report artifact')
    record=_transaction_record(transaction)
    expected=hashlib.sha256(data).hexdigest()
    planned=record['planned_files']
    if name in planned and planned[name]!=expected:raise ValueError('Report changed for identical bound inputs: '+name)
    planned[name]=expected
    _write_transaction(transaction,record)
    target=transaction/'files'/name
    if target.exists():
        if sha(_safe_file(target))!=expected:raise ValueError('Partial report bytes differ: '+name)
    else:
        if name in record['staged_files']:raise ValueError('Committed partial report is missing: '+name)
        _atomic_bytes(target,data)
    if name not in record['staged_files']:
        record['staged_files'].append(name)
        _write_transaction(transaction,record)


def _validate_transaction(transaction, record, source, inputs, destination):
    if record.get('source')!=source:raise ValueError('Report transaction source changed; use a new report directory')
    if record.get('inputs')!=inputs:raise ValueError('Report transaction inputs changed; use a new report directory')
    if not isinstance(record.get('planned_files'),dict) or not isinstance(record.get('staged_files'),list):
        raise ValueError('Invalid report transaction journal')
    if any(name not in REPORT_FILES for name in record['planned_files']):raise ValueError('Unknown transaction file')
    for name in record['staged_files']:
        if name not in record['planned_files']:raise ValueError('Unbound partial report')
        if sha(_safe_file(transaction/'files'/name))!=record['planned_files'][name]:
            raise ValueError('Partial report bytes differ: '+name)
    for name,expected in record.get('preserved_partial',{}).items():
        if name not in REPORT_FILES or sha(_safe_file(transaction/'preserved_partial'/name))!=expected:
            raise ValueError('Preserved partial evidence differs')
    for name in REPORT_FILES:
        target=destination/name
        if name in record.get('published_files',[]) and not target.exists():
            raise ValueError('Published report is missing: '+name)
        if target.exists():
            actual=sha(_safe_file(target))
            if actual not in (record.get('preserved_partial',{}).get(name),record['planned_files'].get(name)):
                raise ValueError('Report output bytes differ: '+name)


def _validate_seal(destination, seal, source, inputs):
    if not isinstance(seal,dict) or seal.get('schema')!=REPORT_SCHEMA:
        raise ValueError('Invalid final report seal')
    if seal.get('source')!=source:raise ValueError('Final report source changed; use a new report directory')
    if seal.get('inputs')!=inputs:raise ValueError('Final report inputs changed; use a new report directory')
    identifier=seal.get('transaction')
    if (not isinstance(identifier,str) or len(identifier)!=32
            or any(char not in '0123456789abcdef' for char in identifier)):
        raise ValueError('Invalid sealed report transaction')
    control=destination/'.book-report'
    transaction=control/'transactions'/identifier
    if sha(_safe_file(transaction/'TRANSACTION.json'))!=seal.get('transaction_record_sha256'):
        raise ValueError('Sealed report transaction evidence differs')
    if read(_safe_file(control/'ACTIVE.json'))!=dict(schema=REPORT_SCHEMA,transaction=identifier):
        raise ValueError('Sealed report pointer differs')
    _validate_transaction(transaction,_transaction_record(transaction),source,inputs,destination)
    if set(seal.get('reports',{}))!=set(REPORT_FILES):raise ValueError('Incomplete final report seal')
    for name,expected in seal['reports'].items():
        if sha(_safe_file(destination/name))!=expected:raise ValueError('Final report bytes differ: '+name)
    final=read(destination/'FINAL_AUDIT.json')
    if (final.get('legacy_delivery_passed') is not True
            or final.get('passed') is not seal.get('complete')
            or final.get('source_manifest_sha256')!=source['manifest_sha256']):
        raise ValueError('Final report declaration differs from seal')
    return final


CURRENT_BOOK_SHA256='2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb'
CURRENT_SUBSECTIONS={
    '2':['2.1','2.2.1','2.2.2','2.3.1','2.3.2','2.3.3','2.4.1','2.4.2','2.4.3',
         '2.5','2.6.1','2.6.2','2.6.3','2.7'],
    '3':['3.1','3.2.1','3.2.2','3.3.1','3.3.2','3.3.3','3.4.1','3.4.2','3.4.3',
         '3.5.1','3.5.2','3.6'],
    '4':['4.1','4.2','4.3','4.4.1','4.4.2','4.4.3','4.5.1','4.5.2','4.5.3','4.6'],
    '5':['5.1','5.2.1','5.2.2','5.3.1','5.3.2','5.4.1','5.4.2','5.4.3','5.5'],
}
CURRENT_PAGE_RANGES={'2':(13,40),'3':(43,71),'4':(75,99),'5':(101,121)}
CURRENT_SECTION_PAGES={
    '2':[(13,14),(15,16),(16,17),(18,19),(19,21),(22,27),(27,29),
         (29,31),(32,33),(33,33),(34,36),(36,37),(37,38),(38,40)],
    '3':[(43,44),(44,46),(46,49),(49,52),(52,56),(56,60),
         (61,62),(62,63),(63,65),(65,67),(67,70),(71,71)],
    '4':[(75,77),(77,79),(79,81),(81,84),(84,88),(88,89),
         (90,92),(92,94),(94,98),(98,99)],
    '5':[(101,103),(103,108),(108,111),(112,113),(113,117),
         (117,118),(118,119),(119,121),(121,121)],
}


def _source_path(root,name,chapter):
    """Accept only portable payload-relative files on Windows and POSIX."""
    if (not isinstance(name,str) or not name or '\\' in name
            or PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive
            or '..' in PurePosixPath(name).parts):
        raise ValueError('Invalid Chapter '+chapter+' source path')
    target=(root/name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError('Unsafe or missing Chapter '+chapter+' source path: '+name)
    return target


def _current_scope(root,chapter,legacy_hash):
    """One shared strict contract for all reviewed chapter maps."""
    current=read(root/('CH0'+chapter+'_SCOPE.json'))
    if (not isinstance(current,dict)
            or current.get('schema')!='chapter'+chapter+'-current-manuscript-v1'
            or current.get('chapter')!=chapter
            or current.get('book_sha256')!=CURRENT_BOOK_SHA256
            or type(current.get('book_pdf_pages')) is not int or current['book_pdf_pages']!=128
            or current.get('legacy_mapping_sha256')!=legacy_hash):
        raise ValueError('Current Chapter '+chapter+' manuscript/mapping identity differs')
    try:
        datetime.date.fromisoformat(current['review_date'])
    except (KeyError,TypeError,ValueError):
        raise ValueError('Invalid current Chapter '+chapter+' review date') from None
    if not isinstance(current.get('note'),str) or not current['note'].strip():
        raise ValueError('Missing current Chapter '+chapter+' provenance note')
    rows=current.get('rows')
    if (not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows)
            or [row.get('subsection') for row in rows]!=CURRENT_SUBSECTIONS[chapter]):
        raise ValueError('Current Chapter '+chapter+' subsection inventory differs')
    source_lines={}
    for row,page_range in zip(rows,CURRENT_SECTION_PAGES[chapter]):
        if (not isinstance(row.get('section'),str)
                or not row['section'].startswith(row['subsection']+': ')
                or not all(isinstance(row.get(key),str) and row[key].strip()
                           for key in ['coverage','implementation','boundary'])
                or not isinstance(row.get('source_paths'),list)
                or not isinstance(row.get('equations'),list)
                or any(not isinstance(eq,str) or not eq.strip() for eq in row['equations'])):
            raise ValueError('Invalid current Chapter '+chapter+' mapping row')
        paths=row['source_paths']
        if any(not isinstance(name,str) for name in paths) or len(set(paths))!=len(paths):
            raise ValueError('Invalid current Chapter '+chapter+' source inventory')
        for name in paths:
            target=_source_path(root,name,chapter)
            if name not in source_lines:
                source_lines[name]=target.read_text(encoding='utf-8').splitlines()
        pages,printed=row.get('pdf_pages'),row.get('printed_pages')
        low,high=CURRENT_PAGE_RANGES[chapter]
        if (not isinstance(pages,list) or not pages
                or any(type(page) is not int or not low<=page<=high for page in pages)
                or pages!=list(range(page_range[0],page_range[1]+1))
                or not isinstance(printed,list)
                or any(type(page) is not int for page in printed)
                or printed!=[page-6 for page in pages]):
            raise ValueError('Invalid current Chapter '+chapter+' manuscript pages')
        anchors=row.get('code_anchors')
        if not isinstance(anchors,list):
            raise ValueError('Invalid current Chapter '+chapter+' code anchors')
        for item in anchors:
            if (not isinstance(item,dict) or item.get('path') not in paths
                    or type(item.get('line')) is not int or item['line']<1
                    or not isinstance(item.get('anchor'),str) or not item['anchor'].strip()):
                raise ValueError('Invalid current Chapter '+chapter+' code anchor')
            lines=source_lines[item['path']]
            if item['line']>len(lines) or item['anchor'] not in lines[item['line']-1]:
                raise ValueError('Current Chapter '+chapter+' code anchor differs: '+item['path'])
    return current


def compose_scope(root):
    """Replace Chapters 2-5 in historical order and preserve mixed provenance."""
    root=Path(root).resolve()
    legacy=read(root/'book_scope.json')
    legacy_hash=sha(root/'book_scope.json')
    current={chapter:_current_scope(root,chapter,legacy_hash) for chapter in CURRENT_SUBSECTIONS}
    combined=[]
    inserted=set()
    for row in legacy['rows']:
        chapter=row['section'].split('.',1)[0]
        if chapter in current:
            if chapter not in inserted:
                combined.extend(current[chapter]['rows'])
                inserted.add(chapter)
        else:
            combined.append(row)
    if inserted!=set(current):
        raise ValueError('Historical mapping is missing a reviewed chapter insertion point')
    # No single manuscript hash describes this deliberately mixed checklist.
    result=dict(legacy,rows=combined,book_sha256=None,provenance_status='mixed')
    result['note']='Composite mapping: current Chapters 2-5; Chapters 1 and 6 retain the historical reviewed mapping. See mapping_provenance for both manuscript identities.'
    provenance=dict(legacy=dict(path='book_scope.json',book_sha256=legacy['book_sha256'],
        mapping_sha256=legacy_hash,note=legacy.get('note')),
        current_chapters=list(CURRENT_SUBSECTIONS),
        other_chapters='Chapters 1 and 6 retain the historical reviewed mapping; not rebound to the current manuscript')
    for chapter,value in current.items():
        name='CH0'+chapter+'_SCOPE.json'
        provenance['chapter'+chapter]=dict(path=name,book_sha256=value['book_sha256'],
            mapping_sha256=sha(root/name),subsections=CURRENT_SUBSECTIONS[chapter],
            review_date=value['review_date'])
    result['mapping_provenance']=provenance
    return result


def scope_provenance_lines(scope):
    """State both manuscript bases and exactly which rows each supports."""
    provenance=scope['mapping_provenance']
    return [
        'Historical reviewed manuscript SHA256 (Chapters 1 and 6 only): `'+provenance['legacy']['book_sha256']+'`.',
        'Current Chapters 2-5 manuscript SHA256: `'+provenance['chapter3']['book_sha256']+'`.',
        'Chapters 2-5 use the current leaf-section maps: '+', '.join(
            '[CH0'+chapter+'_SCOPE.json](../CH0'+chapter+'_SCOPE.json)' for chapter in provenance['current_chapters'])+'. Chapters 1 and 6 retain the historical mapping; this is mixed provenance, not a claim that they were reviewed against the current manuscript.',
        'The retained Chapter 2 obstacle Prox-PINN and its records remain separate from added VI/WAN representatives. [FUSION_SCOPE.json](../FUSION_SCOPE.json) records additional implementations and their pending scientific acceptance; general gradient-constrained VIs remain absent. [OBSTACLE_SCOPE.json](../OBSTACLE_SCOPE.json) preserves the accepted obstacle supplement provenance. Fourier-trunk features in Chapter 4 do not implement input-reconstruction regularization.'
    ]


def _validate_prerequisites():
    manifest_hash=sha(ROOT/'PAYLOAD_MANIFEST.json')
    for chapter in CHAPTERS:
        for stage in ['TRAINING','DELIVERY','VERIFIED']:
            receipt=read(ROOT/'verification'/f'{chapter}_{stage}.json')
            if (not isinstance(receipt,dict) or receipt.get('passed') is not True
                    or receipt.get('payload_sha256')!=manifest_hash):
                raise ValueError('Incomplete delivery: '+chapter+' '+stage)
    audits={c:read(ROOT/RESULTS[c]/('verification.json' if c=='ch03' else 'DELIVERY_AUDIT.json')) for c in CHAPTERS}
    if audits['ch02']['neural_runs']!=18 or audits['ch02']['fem_runs']!=8:raise ValueError('Chapter 2 scope')
    training3=read(ROOT/'results/ch03/final_v1_support/training_audit.json')
    if not training3['passed'] or training3['count']!=57:raise ValueError('Chapter 3 scope')
    if not audits['ch03']['passed'] or audits['ch03']['model_evaluations']!=54:raise ValueError('Chapter 3 evaluation')
    if audits['ch04']['status']!='passed' or audits['ch04']['training_experiments']!=48:raise ValueError('Chapter 4 scope')
    depth=read(ROOT/RESULTS['ch04-depth']/'protocol.json')
    if len(depth['jobs'])!=12:raise ValueError('Chapter 4 depth scope')
    if audits['ch05']['status']!='passed' or audits['ch05']['training_configurations']!=21:raise ValueError('Chapter 5 scope')
    for name in ('CHECKS.json','PREPARATION.json','SMOKE.json'):
        gate=read(ROOT/'verification'/name)
        if gate.get('passed') is not True:raise ValueError('Incomplete report gate: '+name)
        if name in ('CHECKS.json','SMOKE.json') and gate.get('payload_sha256')!=manifest_hash:
            raise ValueError('Report gate belongs to different source: '+name)


def _markdown_bytes(lines,destination):
    prefix='../'*len(destination.relative_to(ROOT).parts)
    return '\n'.join(lines).replace('](../',']('+prefix).encode('utf-8')


def _render_reports(destination,transaction,extensions,stamp):
    scope=compose_scope(ROOT)
    _stage_report(transaction,'BOOK_EXTENSIONS.json',_json_bytes(extensions))
    checks=read(ROOT/'verification/CHECKS.json')
    smoke=read(ROOT/'verification/SMOKE.json')
    head=['# Standalone edition: manuscript-to-code checklist','',f'Generated: {stamp}.',
          *scope_provenance_lines(scope),
          '', 'This checklist follows completion of the retained 156-run standalone training inventory, independent evaluations and audits. Chapters 2-5 use the current reviewed leaf-section maps; Chapters 1 and 6 keep the historical provenance identified above. Separate Chapter 2 obstacle/tau follow-ups retain their own records and do not change the original 156-run count. Mapping review does not constitute new training or relabel old results. Delivery completion does not imply uniform accuracy or strict optimality.','',
          '| Part | Training runs | Results and verification |','|---|---:|---|']
    for ch,count in zip(CHAPTERS,[18,57,48,12,21]):
        head.append(f'| {ch} | {count} | [Formal results](../{RESULTS[ch]}/summary.md); independent audit passed |')
    head+=['','Chapter 2 also includes 8 FEM runs; the 48 Chapter 4 training runs retain 72 model stages. HINTS uses the newly trained VarMiON initialization. Development smoke tests are excluded from formal counts.',
           '', '| Manuscript location | Coverage | Implementation | Limitations |','|---|---|---|---|']
    for row in scope['rows']:
        files=', '.join(f'[{Path(p).name}](../{p})' for p in row['source_paths'])
        head.append(f'| {row["section"]} | {row["coverage"]} | {files or row["implementation"]} | {row["boundary"]} |')
    head+=['','## Added method extensions','',f'Extension artifact verification: {extensions["all_verified"]}; frozen accuracy acceptance: {extensions["all_accuracy_targets_met"]}. The {extensions["expected_cases"]} registered method/seed cases are separate from inherited mainline results. See [BOOK_EXTENSIONS.json](BOOK_EXTENSIONS.json).','', 'Inherited scope statements describe the retained accepted core; source additions and their pending scientific acceptance are recorded separately.','', 'Added state ADMM, interface/obstacle control and temporal representatives remain separately pending scientific acceptance. General geometry, reconstruction-regularized encoders and broader PDE families remain deferred. Neural initialization + CG has left the main scope; the Darcy replication remains paused.','']
    _stage_report(transaction,'BOOK_CHECKLIST_ZH.md',_markdown_bytes(head,destination))
    lines=['# Standalone edition: audit report','',f'Generated: {stamp}.',*scope_provenance_lines(scope),'',
           'Training assets were regenerated in the independent workspace and all 156 formal runs were completed. Previous checkpoints were not used for formal initialization. HINTS uses the newly trained VarMiON in the same workspace, as specified by the method. Chapter 2 saves the final iterate; Chapters 3-5 select models using validation data.','',
           f'Numerical regression: {checks["total_tests"]} registered, {checks.get("total_passed_outcomes", "not recorded")} passed, {checks.get("total_skipped_outcomes", "not recorded")} skipped; optimized-mode checks: {checks["optimized_mode_passed"]}. All {len(smoke["chapter3_cases"])} small-budget checks across Chapter 3 training variants passed.',
           '', 'Final tests for Chapters 3-5 use new random streams declared in advance for the standalone edition, and are generated only after training is complete and model selection is frozen. Chapter 2 uses independent quadrature, physical consistency checks, and FEM convergence checks.',
           '', '| Part | Audit evidence |','|---|---|']
    for ch in CHAPTERS:
        name='verification.json' if ch=='ch03' else 'DELIVERY_AUDIT.json'
        lines.append(f'| {ch} | [{name}](../{RESULTS[ch]}/{name}), [results report](../{RESULTS[ch]}/summary.md) |')
    lines+=['','Accuracy is interpreted in each chapter report. Completing a workflow does not establish convergence. Spatial validation on one fixed instance is not generalization to new instances; extending a fixed-grid prediction is not resolution transfer. Different budgets, data, and physical information do not establish an architecture-family ranking.',
            '', 'The wheel can initialize any new workspace without the original project or upstream repositories. Scientific computing still depends on PyTorch, NumPy, SciPy, and Matplotlib. Ported DeepXDE and Galerkin components retain their licenses and provenance; ocpde_dl provenance is also retained. Licenses are not replaced with one uniform license, and the code is not claimed to be entirely original.','']
    installation=ROOT/'verification/INSTALLATION.json'
    if installation.exists():
        details=read(installation)
        lines+=['Installation used an independent virtual environment sharing the scientific dependencies already available on the server. No clean-operating-system or fully offline dependency installation is claimed. See [INSTALLATION.json](../verification/INSTALLATION.json).','']
    lines+=['Source identity: [PAYLOAD_MANIFEST.json](../PAYLOAD_MANIFEST.json); provenance: [SOURCE_ORIGINS.json](../SOURCE_ORIGINS.json); packaging changes: [SOURCE_CHANGES.json](../SOURCE_CHANGES.json). Chapter manifests separately verify training, model selection, and final artifact identities.','']
    _stage_report(transaction,'AUDIT_REPORT_ZH.md',_markdown_bytes(lines,destination))
    identities={}
    for ch in CHAPTERS:
        for p in (ROOT/RESULTS[ch]).rglob('*'):
            if p.is_file():identities[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in REPORT_FILES[:-1]:
        identities[(destination/name).relative_to(ROOT).as_posix()]=sha(transaction/'files'/name)
    complete=extensions['all_verified'] and extensions['all_accuracy_targets_met']
    _stage_report(transaction,'FINAL_AUDIT.json',_json_bytes(dict(passed=complete,legacy_delivery_passed=True,
           extensions_all_verified=extensions['all_verified'], extensions_all_accuracy_targets_met=extensions['all_accuracy_targets_met'],
           created=stamp,training_configurations=156,
           book_mapping_entries=len(scope['rows']),book_mapping_provenance=scope['mapping_provenance'],
           source_manifest_sha256=sha(ROOT/'PAYLOAD_MANIFEST.json'),
           regression_tests=checks['total_tests'], regression_outcomes={key:checks.get('total_'+key+'_outcomes') for key in ('passed','failed','errors','skipped','xfailed','xpassed')}, chapters=CHAPTERS,files=identities)))


def generate_report(destination=None):
    """Generate/recover a sealed report, or reuse identical sealed bytes.

    This validates/reuses prior scientific evidence; it does not relabel a
    scientific audit under a changed source. Changed inputs require a new
    explicit report directory, e.g. reports/revision-2.
    """
    destination=(ROOT/'reports' if destination is None else Path(destination))
    if not destination.is_absolute():destination=ROOT/destination
    if destination.is_symlink() or any(parent.is_symlink() for parent in destination.parents):
        raise ValueError('Unsafe report output directory')
    destination=destination.resolve()
    reports_root=(ROOT/'reports').resolve()
    if not reports_root.is_relative_to(ROOT.resolve()) or not destination.is_relative_to(reports_root):
        raise ValueError('Report output must be reports/ or a new directory below it')
    destination.mkdir(parents=True,exist_ok=True)
    control=destination/'.book-report'
    control.mkdir(exist_ok=True)
    if control.is_symlink():raise ValueError('Unsafe report control directory')
    with _report_lock(control):
        source=_source_identity()
        _validate_prerequisites()
        seal_path=control/'SEAL.json'
        if seal_path.exists():
            return _validate_seal(destination,read(_safe_file(seal_path)),source,_input_identity())
        active=control/'ACTIVE.json'
        if active.exists():
            pointer=read(_safe_file(active))
            identifier=pointer.get('transaction') if isinstance(pointer,dict) else None
            if (not isinstance(pointer,dict) or pointer.get('schema')!=REPORT_SCHEMA or not isinstance(identifier,str)
                    or len(identifier)!=32 or any(char not in '0123456789abcdef' for char in identifier)):
                raise ValueError('Invalid active report transaction')
            transaction=control/'transactions'/identifier
            record=_transaction_record(transaction)
            inputs=_input_identity()
            _validate_transaction(transaction,record,source,inputs,destination)
        else:
            if (destination/'FINAL_AUDIT.json').exists():
                raise ValueError('Unsealed complete report is not re-signed; retain it and use a new report directory')
            # Native extension verification remains strict. It can refresh its
            # own receipts, so bind inputs only after that action completes.
            extensions=book_extensions.summarize(ROOT/'results/book_extensions',revalidate=True)
            source_after=_source_identity()
            if source_after!=source:raise ValueError('Source changed during extension verification')
            inputs=_input_identity()
            identifier=uuid.uuid4().hex
            transaction=control/'transactions'/identifier
            if any(parent.is_symlink() for parent in transaction.parents):raise ValueError('Unsafe report transaction directory')
            (transaction/'files').mkdir(parents=True)
            record=dict(schema=REPORT_SCHEMA,source=source,inputs=inputs,extensions=extensions,
                        stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        planned_files={},staged_files=[],published_files=[],preserved_partial={})
            for name in REPORT_FILES[:-1]:
                target=destination/name
                if target.exists():
                    expected=sha(_safe_file(target))
                    preserved=transaction/'preserved_partial'/name
                    preserved.parent.mkdir(exist_ok=True)
                    shutil.copyfile(target,preserved)
                    if sha(preserved)!=expected:raise ValueError('Partial report changed while preserving evidence')
                    record['preserved_partial'][name]=expected
            record['partial_provenance']='Any preserved unsealed bytes are historical evidence, not reused scientific assertions.'
            _write_transaction(transaction,record)
            _atomic_bytes(active,_json_bytes(dict(schema=REPORT_SCHEMA,transaction=identifier)))
        _render_reports(destination,transaction,record['extensions'],record['stamp'])
        if _source_identity()!=source or _input_identity()!=inputs:
            raise ValueError('Report source or inputs changed during generation')
        record=_transaction_record(transaction)
        _validate_transaction(transaction,record,source,inputs,destination)
        if set(record['staged_files'])!=set(REPORT_FILES):raise ValueError('Report staging is incomplete')
        for name in REPORT_FILES:
            target=destination/name
            expected=record['planned_files'][name]
            if not target.exists() or sha(_safe_file(target))!=expected:
                _atomic_bytes(target,(transaction/'files'/name).read_bytes())
            if name not in record['published_files']:
                record['published_files'].append(name)
                _write_transaction(transaction,record)
        _validate_transaction(transaction,record,source,_input_identity(),destination)
        complete=record['extensions']['all_verified'] and record['extensions']['all_accuracy_targets_met']
        if _source_identity()!=source:raise ValueError('Source changed during report publication')
        seal=dict(schema=REPORT_SCHEMA,transaction=identifier,source=source,inputs=inputs,
                  reports=record['planned_files'],complete=complete,
                  transaction_record_sha256=sha(transaction/'TRANSACTION.json'))
        _atomic_bytes(seal_path,_json_bytes(seal))
        return _validate_seal(destination,seal,source,_input_identity())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='reports',help='reports or an explicit new reports/revision directory')
    args=parser.parse_args(argv)
    final=generate_report(args.output)
    print('BOOK_DELIVERY_COMPLETE' if final['passed'] else 'LEGACY_BOOK_DELIVERY_COMPLETE_EXTENSIONS_PENDING',flush=True)
    return final


if __name__=='__main__':main()
