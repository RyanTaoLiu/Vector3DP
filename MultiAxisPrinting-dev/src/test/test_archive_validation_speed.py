"""Streaming archive verification preserves legacy errors and duplicate semantics."""
from pathlib import Path
import hashlib,io,sys,unittest,warnings,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.bambuExport import validate_a1_archive

def legacy(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():raise ValueError('Generated 3MF has a corrupt ZIP member.')
        digest=hashlib.md5()
        with archive.open('Metadata/plate_1.gcode') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        expected=archive.read('Metadata/plate_1.gcode.md5').decode().strip().upper()
        if expected!=digest.hexdigest().upper():raise ValueError('Generated 3MF G-code checksum does not match.')

class ArchiveValidationTests(unittest.TestCase):
    def payload(self,plate=b'G1 X1 E1\n',checksum=None,missing=None,duplicate=False):
        out=io.BytesIO()
        with warnings.catch_warnings(),zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as z:
            warnings.simplefilter('ignore',UserWarning)
            if missing!='plate':
                if duplicate:z.writestr('Metadata/plate_1.gcode',b'earlier plate')
                z.writestr('Metadata/plate_1.gcode',plate)
            if missing!='checksum':z.writestr('Metadata/plate_1.gcode.md5',checksum if checksum is not None else hashlib.md5(plate).hexdigest())
            z.writestr('other',b'unique-crc-check-payload')
        return out.getvalue()
    def outcome(self,fn,data):
        try:fn(io.BytesIO(data));return 'accepted'
        except Exception as exc:return type(exc),str(exc)
    def test_valid_and_empty_plate(self):
        for plate in (b'',b'G1 X1 E1\n',b'a'*(1024*1024+7)):
            data=self.payload(plate);self.assertEqual(self.outcome(validate_a1_archive,data),'accepted')
    def test_missing_and_checksum_errors_match(self):
        for data in (self.payload(missing='plate'),self.payload(missing='checksum'),self.payload(checksum=b'0'*32),self.payload(checksum=b'\xff')):
            self.assertEqual(self.outcome(validate_a1_archive,data),self.outcome(legacy,data))
    def test_crc_other_member_and_plate_match(self):
        data=self.payload()
        for corrupted in (data.replace(b'unique-crc-check-payload',b'Unique-crc-check-payload'),data.replace(b'G1 X1 E1\n',b'G1 X2 E1\n')):
            self.assertEqual(self.outcome(validate_a1_archive,corrupted),self.outcome(legacy,corrupted))
            self.assertNotEqual(self.outcome(validate_a1_archive,corrupted),'accepted')
    def test_duplicate_last_named_member_semantics(self):
        for data in (self.payload(duplicate=True),self.payload(plate=b'',duplicate=True),self.payload(duplicate=True,checksum='wrong')):
            self.assertEqual(self.outcome(validate_a1_archive,data),self.outcome(legacy,data))
    def test_duplicate_checksum_and_invalid_zip(self):
        data=io.BytesIO(self.payload())
        with warnings.catch_warnings(),zipfile.ZipFile(data,'a') as z:
            warnings.simplefilter('ignore',UserWarning);z.writestr('Metadata/plate_1.gcode.md5',b'wrong')
        for raw in (data.getvalue(),b'not a zip'):
            self.assertEqual(self.outcome(validate_a1_archive,raw),self.outcome(legacy,raw))

if __name__=='__main__':unittest.main()
