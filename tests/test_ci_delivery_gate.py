import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ci_delivery_gate import AUDIT_FIELDS, GateError, digest, qualified_text, validate_audit


class DeliveryGateTests(unittest.TestCase):
    def good_audit(self):
        return {'observations':75,'expected_scored':16,'actual_scored':16,
                'all_checks_passed':True,'failed_source_record_ids':[],
                'mismatch_counts':dict.fromkeys(AUDIT_FIELDS,0),
                'maximum_absolute_score_difference':0.0}

    def test_exact_hash(self):
        raw = b'alpha\nbeta\n'
        self.assertEqual(qualified_text(raw,digest(raw),'fixture'),raw)

    def test_lf_checkout_reconstructs_crlf_reference(self):
        lf = b'alpha\nbeta\n'; ref = b'alpha\r\nbeta\r\n'
        self.assertEqual(qualified_text(lf,digest(ref),'fixture'),ref)

    def test_crlf_checkout_reconstructs_lf_reference(self):
        lf = b'alpha\nbeta\n'; ref = b'alpha\r\nbeta\r\n'
        self.assertEqual(qualified_text(ref,digest(lf),'fixture'),lf)

    def test_actual_change_is_rejected(self):
        with self.assertRaises(GateError):
            qualified_text(b'changed\n',digest(b'original\r\n'),'fixture')

    def test_whitespace_not_silently_removed(self):
        with self.assertRaises(GateError):
            qualified_text(b'alpha \nbeta\n',digest(b'alpha\r\nbeta\r\n'),'fixture')

    def test_invalid_hash_is_rejected(self):
        with self.assertRaises(GateError):
            qualified_text(b'alpha\n','bad hash','fixture')

    def test_valid_audit(self):
        self.assertEqual(validate_audit(self.good_audit(),75,16,'fixture'),0.0)

    def test_score_mismatch_is_rejected(self):
        audit=self.good_audit(); audit['mismatch_counts']['score']=1
        with self.assertRaises(GateError):
            validate_audit(audit,75,16,'fixture')

    def test_missing_field_is_rejected(self):
        audit=self.good_audit(); del audit['mismatch_counts']['threshold_exceeded']
        with self.assertRaises(GateError):
            validate_audit(audit,75,16,'fixture')

    def test_wrong_coverage_rejected(self):
        audit=self.good_audit(); audit['actual_scored']=15
        with self.assertRaises(GateError):
            validate_audit(audit,75,16,'fixture')

    def test_nonfinite_score_error_rejected(self):
        audit=self.good_audit(); audit['maximum_absolute_score_difference']=float('nan')
        with self.assertRaises(GateError):
            validate_audit(audit,75,16,'fixture')

    def test_boolean_mismatch_count_not_integer(self):
        audit=self.good_audit(); audit['mismatch_counts']['score']=False
        with self.assertRaises(GateError):
            validate_audit(audit,75,16,'fixture')


if __name__=='__main__':
    unittest.main()
