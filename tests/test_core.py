"""Model-independent correctness checks for the selected pipeline."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from staff_tracker.config import TrackingConfig, ROOT
from staff_tracker import sampling, tag_flow, geometry, person_detector, tracking, repair, export, fusion
from staff_tracker.io_utils import read_csv


class CoreTests(unittest.TestCase):
    def test_sampling_changes_with_motion(self):
        cfg = TrackingConfig()
        still,_ = sampling.adaptive_schedule([0.0]*50,0,50,25,cfg)
        moving,_ = sampling.adaptive_schedule([1.0]*50,0,50,25,cfg)
        self.assertEqual(still,[0,13,26,39])
        self.assertGreater(len(moving),len(still))
        self.assertLessEqual(max(np.diff(moving)),3)
        self.assertEqual(sampling.motion_score(np.zeros((240,320),np.uint8),np.full((240,320),50,np.uint8)),0)

    def test_strict_tag_boundary_and_dark_gate(self):
        supported = tag_flow.Anchor(0,0,20,20,.73,.81,.71,.65,'person_supported_candidate')
        visual = tag_flow.Anchor(0,0,20,20,.85,.80,.60,0.,'review_no_association')
        weak = tag_flow.Anchor(0,0,20,20,.84,.93,.69,0.,'review_no_association')
        self.assertTrue(tag_flow.strict_eligible(supported,100))
        self.assertTrue(tag_flow.strict_eligible(visual,35))
        self.assertFalse(tag_flow.strict_eligible(weak,100))
        self.assertFalse(tag_flow.strict_eligible(visual,34.9))

    def test_person_association_and_soft_fusion(self):
        a=tag_flow.Anchor(0,0,30,30,.9,.9,.8,.8,'person_supported_candidate')
        p=dict(box=(10,10,50,50),confidence=.8,source='global')
        q=dict(box=(20,20,60,60),confidence=.7,source='global')
        self.assertEqual(person_detector.choose_person(a,[p])[0],p)
        self.assertIsNone(person_detector.choose_person(a,[p,q],[p,q])[0])
        c=fusion.Candidate(0,0,150,150,.92,.8,.8)
        self.assertEqual(fusion.fuse(c,[])['fusion_score'],.8)
        self.assertGreater(fusion.fuse(c,[fusion.Person(100,100,200,200,.9)])['person_support'],0)
        self.assertAlmostEqual(geometry.iou((0,0,10,10),(0,0,10,10)),1.)

    def test_interpolation_same_hypothesis_and_no_extrapolation(self):
        rows=[dict(frame=i,staff_state='unknown',released_track_id=None,dark_frame=0,body_confirmed=0,body_anchor_frame=None) for i in range(5)]
        tracking.observation_into(rows[0],(0,0,20,20),1,True,tracking.DIRECT,'global',0,.8)
        tracking.observation_into(rows[3],(30,0,50,20),1,True,tracking.REDETECTED,'roi',0,.8)
        self.assertEqual(tracking.interpolate(rows,3),2)
        self.assertEqual(rows[1]['body_x1'],10.)
        self.assertEqual(rows[4]['staff_state'],'unknown')

    def test_recorded_repair_and_export(self):
        base=read_csv(ROOT/'reproduction'/'frame_states_base.csv')
        pilot=read_csv(ROOT/'reproduction'/'florence_pilot.csv')
        final,report,counts=repair.repair(base,pilot,25,6,960,720)
        self.assertEqual(counts['new_keyframes'],2)
        self.assertEqual(counts['new_interpolated_frames'],7)
        self.assertEqual(counts['repeated_static_review_cue'],2)
        self.assertEqual(sum(repair.box_of(r) is not None for r in final),319)
        for a,b in zip(base,final):
            self.assertEqual(a['tag_state'],b['tag_state'])
            self.assertEqual(repair.tag_of(a),repair.tag_of(b))
        with tempfile.TemporaryDirectory() as t:
            n, count=export.export(final,25,Path(t))
            self.assertEqual((n,count),(319,35))
            expected=read_csv(ROOT/'results'/'staff_frame_predictions.csv')
            actual=read_csv(Path(t)/'staff_frame_predictions.csv')
            self.assertEqual(expected,actual)


if __name__=='__main__':unittest.main()
