from tempfile import TemporaryDirectory
from unittest import TestCase
from pathlib import Path
import tft_runtime
import torch
from tft_ppo_allocate import activity_stats, family_mean
from tft_ppo_brain import DEFAULT_WIDTHS, DISTILLED_WIDTHS, KWinners, PPOBrain, load_brain_checkpoint, save_brain


class AllocationTests(TestCase):
    def test_total_budget(self):
        self.assertEqual(DEFAULT_WIDTHS, (8192,5760,10624))
        self.assertEqual(sum(DEFAULT_WIDTHS),sum(DISTILLED_WIDTHS))
        self.assertEqual(sum(DEFAULT_WIDTHS),24576)

    def test_open_gate_still_requires_positive_response(self):
        x = torch.tensor([[-1.,0.,.5,1.,3.,4.]],requires_grad=True)
        out = KWinners(1.)(x)
        torch.testing.assert_close(out,torch.relu(x))
        out.sum().backward()
        torch.testing.assert_close(x.grad, (x>0).float())
        self.assertEqual(int(KWinners(.5)(x).count_nonzero()),3)

    def test_measurements(self):
        stats = activity_stats(torch.tensor([[0.,1.,2.,0.],[2.,0.,2.,0.]]))
        self.assertEqual((stats["ever"],stats["always"],stats["switching"]),(3,1,2))
        self.assertEqual(stats["usage"],.5)
        self.assertEqual(stats["active"],2)

    def test_family_layout(self):
        source = torch.tensor([[1.],[9.],[2.],[8.],[3.],[7.],[100.]])
        torch.testing.assert_close(family_mean(source,2),torch.tensor([[2.],[8.]]))

    def test_resume_custom_layout_and_gate(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"m.pt"
            for rate in (.5,1.):
                m = PPOBrain(8,3,active_ratio=rate,widths=(10,20,12)).eval()
                save_brain(m,path,{"allocation":{"samples":25}})
                copy,extra = load_brain_checkpoint(path)
                self.assertEqual(extra["allocation"]["samples"],25)
                self.assertEqual(copy.hid[2].ratio,rate)
                self.assertEqual(copy.widths,(10,20,12))
                x = torch.rand(4,8)
                torch.testing.assert_close(copy.activity(x),m.activity(x))
