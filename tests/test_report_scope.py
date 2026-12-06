"""Current leaf maps must preserve explicit mixed-manuscript provenance."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from neuralpde_book.workspace import payload


class ReportScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=payload()
        with patch.object(sys,'path',[str(cls.source),*sys.path]):
            spec=importlib.util.spec_from_file_location('reference_scope_report',cls.source/'book_report.py')
            cls.report=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.report)
        cls.legacy=json.loads((cls.source/'book_scope.json').read_text(encoding='utf-8'))
        cls.maps={ch:json.loads((cls.source/f'CH0{ch}_SCOPE.json').read_text(encoding='utf-8')) for ch in '2345'}

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for name in ['book_scope.json']+[f'CH0{ch}_SCOPE.json' for ch in '2345']:
            shutil.copyfile(self.source/name,self.root/name)
        paths={name for current in self.maps.values() for row in current['rows'] for name in row['source_paths']}
        for name in paths:
            destination=self.root/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(self.source/name,destination)

    def write_current(self,chapter,value):
        (self.root/f'CH0{chapter}_SCOPE.json').write_text(json.dumps(value),encoding='utf-8')

    def test_real_payload_replaces_all_current_leaf_rows_and_preserves_other_chapters(self):
        result=self.report.compose_scope(self.source)
        current=[r for r in result['rows'] if r['section'].startswith(('2.','3.','4.','5.'))]
        self.assertEqual(current,[r for ch in '2345' for r in self.maps[ch]['rows']])
        self.assertEqual(len(current),45)
        self.assertEqual(len(result['rows']),50)
        old=[r for r in self.legacy['rows'] if not r['section'].startswith(('2.','3.','4.','5.'))]
        new=[r for r in result['rows'] if not r['section'].startswith(('2.','3.','4.','5.'))]
        self.assertEqual(new,old)
        self.assertEqual(len(new),5)

    def test_overlay_is_read_only_and_keeps_the_original_chapter_order(self):
        before={p.relative_to(self.root).as_posix():p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        rows=self.report.compose_scope(self.root)['rows']
        # Four historical introductory rows precede the reviewed chapters.
        self.assertEqual(rows[:4],self.legacy['rows'][:4])
        self.assertEqual(rows[4:18],self.maps['2']['rows'])
        self.assertEqual(rows[18:30],self.maps['3']['rows'])
        self.assertEqual(rows[30:40],self.maps['4']['rows'])
        self.assertEqual(rows[40:49],self.maps['5']['rows'])
        self.assertEqual(rows[-1],self.legacy['rows'][-1])
        after={p.relative_to(self.root).as_posix():p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(after,before)

    def test_report_names_both_manuscripts_and_the_four_current_maps(self):
        result=self.report.compose_scope(self.root)
        text='\n'.join(self.report.scope_provenance_lines(result))
        self.assertIn(self.legacy['book_sha256'],text)
        self.assertIn(self.maps['3']['book_sha256'],text)
        self.assertIn('Chapters 1 and 6 retain the historical mapping',text)
        self.assertIn('mixed provenance',text)
        self.assertIn('OBSTACLE_SCOPE.json',text)
        self.assertIn('Fourier-trunk',text)
        self.assertIsNone(result['book_sha256'])
        self.assertEqual(result['provenance_status'],'mixed')
        self.assertIn('current Chapters 2-5',result['note'])
        provenance=result['mapping_provenance']
        self.assertEqual(provenance['legacy']['note'],self.legacy['note'])
        self.assertEqual(provenance['current_chapters'],list('2345'))
        for ch in '2345':
            name=f'CH0{ch}_SCOPE.json'
            self.assertIn(name,text)
            self.assertEqual(provenance['chapter'+ch]['mapping_sha256'],hashlib.sha256((self.root/name).read_bytes()).hexdigest())

    def test_missing_current_map_does_not_fall_back_to_old_references(self):
        for ch in '2345':
            path=self.root/f'CH0{ch}_SCOPE.json'
            previous=path.read_bytes();path.unlink()
            with self.subTest(chapter=ch),self.assertRaises(FileNotFoundError):self.report.compose_scope(self.root)
            path.write_bytes(previous)

    def test_wrong_manuscript_schema_chapter_or_pdf_identity_is_rejected(self):
        for ch in '2345':
            for key,value in [('book_sha256','0'*64),('schema','unknown'),('chapter','1'),('book_pdf_pages',127)]:
                current=copy.deepcopy(self.maps[ch]);current[key]=value;self.write_current(ch,current)
                with self.subTest(chapter=ch,key=key),self.assertRaisesRegex(ValueError,'identity differs'):
                    self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])

    def test_missing_duplicate_or_reordered_subsections_are_rejected(self):
        for ch in '2345':
            expected=self.maps[ch]['rows']
            variants=[expected[:-1],expected+[expected[-1]],[expected[1],expected[0],*expected[2:]]]
            for rows in variants:
                current=copy.deepcopy(self.maps[ch]);current['rows']=rows;self.write_current(ch,current)
                with self.subTest(chapter=ch,count=len(rows)),self.assertRaisesRegex(ValueError,'inventory differs'):
                    self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])

    def test_legacy_mapping_drift_is_rejected_by_all_map_bindings(self):
        legacy=copy.deepcopy(self.legacy);legacy['rows'][0]['boundary']='changed historical statement'
        (self.root/'book_scope.json').write_text(json.dumps(legacy))
        with self.assertRaisesRegex(ValueError,'identity differs'):self.report.compose_scope(self.root)

    def test_escape_absolute_windows_drive_and_missing_code_paths_are_rejected(self):
        for ch in '2345':
            for name in ['../outside.py',str(self.root.parent/'outside.py'),'C:/outside.py','missing.py','src\\bad.py']:
                current=copy.deepcopy(self.maps[ch]);current['rows'][0]['source_paths']=[name];self.write_current(ch,current)
                with self.subTest(chapter=ch,path=name),self.assertRaises(ValueError):self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])

    def test_current_page_lists_and_printed_offset_are_verified(self):
        for ch in '2345':
            for key,value in [('pdf_pages',[]),('pdf_pages',[True]),('pdf_pages',[128]),
                              ('printed_pages',[999]),('printed_pages',[False])]:
                current=copy.deepcopy(self.maps[ch]);current['rows'][0][key]=value;self.write_current(ch,current)
                with self.subTest(chapter=ch,key=key,value=value),self.assertRaisesRegex(ValueError,'manuscript pages'):
                    self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])
        for ch,page in [('2',15),('3',45),('4',78),('5',104)]:
            current=copy.deepcopy(self.maps[ch])
            current['rows'][0]['pdf_pages']=[page]
            current['rows'][0]['printed_pages']=[page-6]
            self.write_current(ch,current)
            with self.subTest(chapter=ch,wrong_leaf_page=page),self.assertRaisesRegex(ValueError,'manuscript pages'):
                self.report.compose_scope(self.root)
            self.write_current(ch,self.maps[ch])

    def test_stale_or_out_of_inventory_code_anchors_are_rejected(self):
        for ch in '2345':
            index=next(i for i,row in enumerate(self.maps[ch]['rows']) if row['code_anchors'])
            for key,value in [('line',10**6),('line',True),('anchor','missing exact implementation anchor'),('path','book_scope.json')]:
                current=copy.deepcopy(self.maps[ch]);current['rows'][index]['code_anchors'][0][key]=value
                self.write_current(ch,current)
                with self.subTest(chapter=ch,key=key),self.assertRaisesRegex(ValueError,'code anchor'):
                    self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])

    def test_empty_boundaries_or_malformed_rows_cannot_claim_coverage(self):
        for ch in '2345':
            for key,value in [('boundary',' '),('implementation',''),('coverage',None),('equations','not a list')]:
                current=copy.deepcopy(self.maps[ch]);current['rows'][0][key]=value;self.write_current(ch,current)
                with self.subTest(chapter=ch,key=key),self.assertRaisesRegex(ValueError,'mapping row'):
                    self.report.compose_scope(self.root)
                self.write_current(ch,self.maps[ch])

    def test_added_source_does_not_claim_formal_scientific_acceptance(self):
        ch2={row['subsection']:row for row in self.maps['2']['rows']}
        self.assertIn('only a lower-obstacle',ch2['2.5']['implementation'])
        self.assertIn('General gradient-constrained VIs remain absent',ch2['2.5']['boundary'])
        self.assertIn('chapters/ch02_vi/core.py',ch2['2.5']['source_paths'])
        self.assertIn('chapters/ch02_wan/core.py',ch2['2.4.2']['source_paths'])
        self.assertEqual(ch2['2.5']['extension_acceptance'],'pending_formal_scientific_validation')
        ch4={row['subsection']:row for row in self.maps['4']['rows']}
        self.assertIn('not an input-reconstruction decoder',ch4['4.4.2']['boundary'])
        ch5={row['subsection']:row for row in self.maps['5']['rows']}
        for section in ['5.3.1','5.3.2','5.4.1','5.4.2','5.4.3']:
            self.assertIn('representative implementation',ch5[section]['coverage'])
            self.assertTrue(ch5[section]['source_paths'])
            self.assertEqual(ch5[section]['extension_acceptance'],'pending_formal_scientific_validation')
        self.assertIn('chapters/ch05_state_admm/algorithm.py',ch5['5.2.2']['source_paths'])
        self.assertIn('do not certify neural-inner convergence',ch5['5.2.2']['boundary'])



if __name__=='__main__':unittest.main()
