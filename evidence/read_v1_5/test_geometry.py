"""Independent numerical and corruption fixtures for the archive geometry verifier."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


pkg=Path(__file__).resolve().parent
source=pkg/"geometry_checks.py"
if not source.exists(): source=pkg/"read15_geometry_checks.py"
spec=importlib.util.spec_from_file_location("independent_geometry_checks",source)
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class GeometryVerifierTests(unittest.TestCase):
    def test_raw_routes_and_corruption(self):
        raw=list(range(64))
        scaled=[x/5. for x in raw]
        logits=[(x%11)/7 for x in raw]
        ids=[63,62,61,60]
        route=dict(write_logits=raw,write_logits_scaled=scaled,selected_slots=ids,
                   selected_weights=v.softmax([scaled[i] for i in ids]),read_logits_scaled=logits,alpha=v.softmax(logits))
        rep=v.Report()
        v.route(route,5,rep)
        self.assertEqual(rep.count["arm_routes"],1)
        for field,val in (("selected_slots",[62,63,61,60]),("write_logits_scaled",raw),
                          ("selected_weights",[.25]*4),("alpha",[1/64]*64),("read_logits_scaled",[float("nan")]*64)):
            corrupt=dict(route)
            corrupt[field]=val
            with self.subTest(field=field),self.assertRaises(ValueError):
                v.route(corrupt,5,rep)

    def test_geometry_reconstruction_and_invalid_sign(self):
        r=dict(content_norm=3.,routing_norm=4.,delta_mix_norm=5.,mix_cross_dot=0.,
               content_total_dot=9.,routing_total_dot=16.,mix_max_abs_error=0.,
               linear_content_margin=1.5,linear_routing_margin=-.25,linear_mix_margin=1.25)
        v.check_components(r,False,v.Report())
        for key in ("content_total_dot","mix_cross_dot","linear_mix_margin","routing_norm"):
            c=dict(r)
            c[key]+=.1
            with self.subTest(key=key),self.assertRaises(ValueError):
                v.check_components(c,False,v.Report())
        # True mixture [3,4] measured with 1e-7 rounding error in its first coordinate.
        r.update(mix_max_abs_error=1e-7,delta_mix_norm=v.l2([3.0000001,4]),content_total_dot=9.0000003)
        v.check_components(r,False,v.Report())

    def test_matched_norm_and_zero_exceptions(self):
        record=dict(a=1,b=0,c=0,v=0,scores=[1]+[0]*31)
        def scores():
            return {a:deepcopy(record) for a in v.ARMS}
        iv,native={},{}
        for mode in v.MODES:
            for scale in v.SCALES:
                name=mode+"_"+scale
                n=1. if scale=="matched" else 2.
                norms={k:n for k in v.ARMS}
                if mode in ("patch","no_write"): norms["zero"]=0
                iv[name]=dict(**scores(),norm=n,D=0.,control_norms=norms)
                native[name]=scores()
        row=dict(native=native,intervention_stages=iv,stages=dict(mix=deepcopy(iv["identity_raw"]),
                                                                 injected=deepcopy(iv["ordinary_raw"])))
        rep=v.Report()
        v.control_matrix(row,deepcopy(row),1.,rep)
        self.assertEqual(rep.count["matched_norms"],len(v.MODES)*len(v.ARMS))
        self.assertEqual(rep.count["zero_directions"],2)
        b=deepcopy(row)
        b["intervention_stages"]["patch_matched"]["control_norms"]["zero"]=1.
        with self.assertRaises(ValueError): v.control_matrix(b,row,1.,v.Report())
        c=deepcopy(row)
        c["native"]["shared_raw"]["swapped"]["v"]=2
        with self.assertRaises(ValueError): v.control_matrix(c,row,1.,v.Report())

if __name__=="__main__":
    unittest.main()
