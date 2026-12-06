"""Pure standard-library source-profile gates; no model, data or training imports."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import book_source as api
except ModuleNotFoundError as error:
    if error.name != 'book_source':
        raise
    helper = Path(__file__).resolve().parent.parent/'book_source.py'
    if not helper.is_file():
        raise
    spec = importlib.util.spec_from_file_location('book_source', helper)
    api = importlib.util.module_from_spec(spec)
    import sys
    sys.modules['book_source'] = api
    spec.loader.exec_module(api)


class SourceProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'payload'
        self.root.mkdir()
        self.write('book_source.py',b'# isolated source helper fixture\n')
        self.write('chapters/ch05_delivery/protocol.py',b'# isolated provenance gate\n')
        self.write('src/example/model.py',b'VALUE = 1\n')
        self.freeze()

    def write(self,name,content):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
        return path

    def freeze(self,marker=False,identity=api.CURRENT_PROFILE):
        files={p.relative_to(self.root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in self.root.rglob('*') if p.is_file()
               and p.name not in {'PAYLOAD_MANIFEST.json','WORKSPACE.json'}}
        record={'files':files}
        if identity!='__missing__':record['identity']=identity
        self.manifest=self.root/'PAYLOAD_MANIFEST.json'
        self.manifest.write_text(json.dumps(record),encoding='utf-8')
        if marker:self.marker()
        return record

    def marker(self,**changes):
        value={'payload_sha256':hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
               'source_files':len(json.loads(self.manifest.read_text(encoding='utf-8'))['files'])}
        value.update(changes)
        self.write('WORKSPACE.json',json.dumps(value).encode('utf-8'))

    def change_record(self,change):
        record=json.loads(self.manifest.read_text(encoding='utf-8'));change(record)
        self.manifest.write_text(json.dumps(record),encoding='utf-8')

    def symlink(self,target,link,is_dir=False):
        try:os.symlink(target,link,target_is_directory=is_dir)
        except (OSError,NotImplementedError) as error:self.skipTest('symlink unavailable: '+str(error))

    def test_current_tree_accepts_without_marker_and_reports_manifest_digest(self):
        record=api.verify_current_profile(self.root)
        self.assertEqual(record['identity'],api.CURRENT_PROFILE)
        self.assertEqual(record['payload_sha256'],hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(len(record['files']),3)

    def test_marker_binds_manifest_and_declared_file_count(self):
        self.marker();self.assertIsNotNone(api.verify_current_profile(self.root))
        for count in (0,True,'3'):
            with self.subTest(count=count):
                self.marker(source_files=count)
                with self.assertRaisesRegex(ValueError,'inventory'):api.verify_current_profile(self.root)

    def test_missing_marker_is_allowed_but_present_invalid_marker_is_rejected(self):
        for content in (b'[]',b'not-json',b'{}'):
            with self.subTest(content=content):
                self.write('WORKSPACE.json',content)
                with self.assertRaises(ValueError):api.verify_current_profile(self.root)

    def test_unlisted_and_missing_source_files_fail(self):
        extra=self.write('src/example/extra.py',b'VALUE = 2\n')
        with self.assertRaisesRegex(ValueError,'unlisted'):api.verify_current_profile(self.root)
        extra.unlink();(self.root/'src/example/model.py').unlink()
        with self.assertRaisesRegex(ValueError,'missing'):api.verify_current_profile(self.root)

    def test_modified_source_rejected(self):
        self.write('src/example/model.py',b'VALUE = 2\n')
        with self.assertRaisesRegex(ValueError,'identity mismatch'):api.verify_current_profile(self.root)

    def test_manifest_rewrite_is_rejected_by_the_existing_workspace_anchor(self):
        self.marker();self.write('src/example/model.py',b'VALUE = 2\n');self.freeze()
        with self.assertRaisesRegex(ValueError,'Workspace manifest'):api.verify_current_profile(self.root)

    def test_runtime_outputs_and_caches_do_not_change_source_identity(self):
        first=api.verify_current_profile(self.root)
        for name in ('data/train.npz','development/check.json','logs/run.log','reports/check.json',
                     'results/model.pt','verification/check.json','CURRENT_TASK.json','.book-running.lock',
                     'src/example/__pycache__/model.pyc','src/example/.pytest_cache/README.md',
                     'src/example/unpacked.pyc','src/example/unpacked.pyo'):
            self.write(name,b'generated')
        self.assertEqual(first,api.verify_current_profile(self.root))

    def test_nested_data_directory_is_source_not_a_runtime_exemption(self):
        self.write('src/example/data/unlisted.py',b'UNLISTED = 1\n')
        with self.assertRaisesRegex(ValueError,'unlisted'):api.verify_current_profile(self.root)

    def test_old_unknown_and_null_profiles_are_not_current_source_permissions(self):
        for identity in ('audit-20261201','gpt-book-continuation-20261202','unknown',None,1):
            with self.subTest(identity=identity):
                self.change_record(lambda x:x.update(identity=identity))
                with self.assertRaisesRegex(ValueError,'Unsupported'):api.verify_current_profile(self.root)

    def test_no_identity_or_manifest_selects_legacy_checks_not_success(self):
        self.change_record(lambda x:x.pop('identity'))
        self.assertIsNone(api.verify_current_profile(self.root))
        self.manifest.unlink();self.assertIsNone(api.verify_current_profile(self.root))

    def test_marker_without_manifest_cannot_select_legacy_fallback(self):
        self.marker();self.manifest.unlink()
        with self.assertRaisesRegex(ValueError,'requires'):api.verify_current_profile(self.root)

    def test_marker_hash_is_checked_even_for_no_identity_fallback(self):
        self.change_record(lambda x:x.pop('identity'));self.marker(payload_sha256='0'*64)
        with self.assertRaisesRegex(ValueError,'Workspace manifest'):api.verify_current_profile(self.root)

    def test_empty_malformed_manifest_and_digest_are_rejected(self):
        original=self.manifest.read_bytes()
        for content in (b'[]',b'null',b'bad-json',json.dumps({'identity':api.CURRENT_PROFILE,'files':{}}).encode(),
                        json.dumps({'identity':api.CURRENT_PROFILE,'files':{'a.py':'bad-digest'}}).encode()):
            with self.subTest(content=content):
                self.manifest.write_bytes(content)
                with self.assertRaises(ValueError):api.verify_current_profile(self.root)
        self.manifest.write_bytes(original)

    def test_noncanonical_escaping_runtime_and_self_paths_are_rejected(self):
        original=self.manifest.read_bytes()
        for name in ('../escape.py','/absolute.py','C:/absolute.py','C:relative.py',
                     'src\\example.py','src//example.py','./source.py','a/../source.py',
                     'model.py:stream','PAYLOAD_MANIFEST.json','WORKSPACE.json',
                     'results/model.pt','src/__pycache__/model.pyc'):
            with self.subTest(name=name):
                self.manifest.write_bytes(original)
                self.change_record(lambda x:x['files'].update({name:'0'*64}))
                with self.assertRaises(ValueError):api.verify_current_profile(self.root)

    def test_duplicate_json_keys_are_rejected_including_duplicate_inventory_names(self):
        for raw in ('{"identity":"'+api.CURRENT_PROFILE+'","identity":"'+api.CURRENT_PROFILE+'","files":{}}',
                    '{"identity":"'+api.CURRENT_PROFILE+'","files":{"x":"a","x":"b"}}'):
            with self.subTest(raw=raw):
                self.manifest.write_text(raw,encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'Duplicate'):api.verify_current_profile(self.root)

    def test_required_protocol_and_historical_dependencies_must_be_listed(self):
        profile=api.verify_current_profile(self.root)
        api.require_profile_files(profile,['book_source.py','chapters/ch05_delivery/protocol.py'])
        with self.assertRaisesRegex(ValueError,'omits dependency'):
            api.require_profile_files(profile,['chapters/ch05_delivery/not-listed.py'])
        with self.assertRaises(ValueError):api.require_profile_files(profile,['../escape'])
        with self.assertRaises(ValueError):api.require_profile_files({'identity':'audit-20261201','files':profile['files']},[])

    def test_source_symlink_is_rejected_even_when_the_target_hash_matches(self):
        target=self.root/'src/example/model.py';target.unlink()
        outside=Path(self.tmp.name)/'outside.py';outside.write_bytes(b'VALUE = 1\n')
        self.symlink(outside,target)
        with self.assertRaisesRegex(ValueError,'Unsafe'):api.verify_current_profile(self.root)

    def test_symlinked_source_or_runtime_directory_is_rejected(self):
        outside=Path(self.tmp.name)/'outside';outside.mkdir()
        self.symlink(outside,self.root/'results',True)
        with self.assertRaisesRegex(ValueError,'Unsafe source directory'):api.verify_current_profile(self.root)

    def test_broken_manifest_symlink_is_rejected(self):
        self.manifest.unlink();self.symlink(self.root/'missing',self.manifest)
        with self.assertRaises(ValueError):api.verify_current_profile(self.root)

    def test_broken_workspace_marker_symlink_is_rejected(self):
        self.symlink(self.root/'missing',self.root/'WORKSPACE.json')
        with self.assertRaises(ValueError):api.verify_current_profile(self.root)

    def test_source_root_symlink_is_rejected(self):
        alias=Path(self.tmp.name)/'alias';self.symlink(self.root,alias,True)
        with self.assertRaisesRegex(ValueError,'real directory'):api.verify_current_profile(alias)

    def test_manifest_mutation_during_hashing_is_rejected(self):
        original=api._sha;changed=False
        def mutate(path):
            nonlocal changed
            value=original(path)
            if not changed:
                self.manifest.write_bytes(self.manifest.read_bytes()+b'\n');changed=True
            return value
        with patch.object(api,'_sha',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed during'):api.verify_current_profile(self.root)


class OldSourcesHookTests(unittest.TestCase):
    MODULES=("ch04","ch04_adaptation","ch04_operator_learning",
             "ch04_operator_adaptation","ch04_completion","ch04_delivery","ch05")

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"payload";self.root.mkdir()
        (self.root/"book_source.py").write_text("# helper fixture\n",encoding="utf-8")
        for name in self.MODULES:
            folder=self.root/"chapters"/name;folder.mkdir(parents=True)
            source=folder/"source.py";source.write_text("VALUE = 1\n",encoding="utf-8")
            (folder/"RUNTIME_MANIFEST.json").write_text(
                json.dumps({"source.py":hashlib.sha256(source.read_bytes()).hexdigest()}),encoding="utf-8")
        (self.root/"chapters/ch05_delivery").mkdir(parents=True,exist_ok=True)
        (self.root/"chapters/ch05_delivery/protocol.py").write_text("# protocol fixture\n",encoding="utf-8")
        hook=Path(__file__).with_name("OLD_SOURCES_HOOK.txt")
        env={"Path":Path,"json":json,"sha":lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(),
             "__file__":str(self.root/"chapters/ch05_delivery/protocol.py")}
        exec(compile(hook.read_text(encoding="utf-8-sig"),str(hook),"exec"),env)
        self.old_sources=env["old_sources"]

    def freeze(self,identity=api.CURRENT_PROFILE):
        manifest=self.root/"PAYLOAD_MANIFEST.json"
        files={p.relative_to(self.root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in self.root.rglob("*") if p.is_file() and p.name not in {"PAYLOAD_MANIFEST.json","WORKSPACE.json"}}
        manifest.write_text(json.dumps({"identity":identity,"files":files}),encoding="utf-8")
        (self.root/"WORKSPACE.json").write_text(json.dumps({
            "payload_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"source_files":len(files)}),encoding="utf-8")

    def test_no_identity_fallback_enforces_historical_runtime_hashes(self):
        self.assertEqual({r["module"] for r in self.old_sources()},set(self.MODULES))
        (self.root/"chapters/ch04/source.py").write_text("VALUE = 2\n",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"old frozen source changed"):self.old_sources()

    def test_fresh_profile_accepts_current_sources_without_rewriting_history(self):
        historical={p:p.read_bytes() for p in self.root.glob("chapters/*/RUNTIME_MANIFEST.json")}
        (self.root/"chapters/ch04/source.py").write_text("VALUE = 2\n",encoding="utf-8")
        self.freeze();previous=Path.cwd()
        try:
            os.chdir(self.tmp.name)
            report=self.old_sources()
        finally:os.chdir(previous)
        self.assertEqual({r["module"] for r in report},set(self.MODULES))
        self.assertTrue(all(r["source_profile"]==api.CURRENT_PROFILE for r in report))
        self.assertEqual(historical,{p:p.read_bytes() for p in historical})

    def test_old_profile_label_cannot_authorize_the_modified_sources(self):
        (self.root/"chapters/ch04/source.py").write_text("VALUE = 2\n",encoding="utf-8")
        self.freeze(identity="audit-20261201")
        with self.assertRaisesRegex(ValueError,"Unsupported"):self.old_sources()

    def test_complete_actual_inventory_still_requires_all_historical_dependency_names(self):
        (self.root/"chapters/ch04/source.py").unlink();self.freeze()
        self.assertIsNotNone(api.verify_current_profile(self.root))
        with self.assertRaisesRegex(ValueError,"omits dependency"):self.old_sources()


if __name__=='__main__':unittest.main()
