"""The curated name wins over a higher-scoring variant when it detects anything."""
import numpy as np
import torch

from spark_bench.libero_pro.perception import prompts as perception


class _Sam:
    def __init__(self, table):
        self.table = table

    def load_models(self, load_da3=False):
        pass

    class _Inner:
        def __init__(self, table):
            self.table = table

        def set_image(self, img):
            return None

        def set_text_prompt(self, prompt, state):
            n, conf = self.table.get(prompt, (0, 0.0))
            if n == 0:
                return {}
            masks = torch.zeros((n, 4, 4), dtype=torch.bool)
            masks[:, 1, 1] = True
            return {'masks': masks, 'scores': torch.full((n,), conf)}

    @property
    def _sam3(self):
        return self._Inner(self.table)


def test_name_wins_when_it_fires(monkeypatch):
    table = {'alphabet soup': (12, 0.14), 'Campbell soup can': (1, 0.95)}
    monkeypatch.setattr(perception, 'get_sam3', lambda: _Sam(table))
    chosen = perception._score_variants(np.zeros((4, 4, 3), np.uint8),
                                        {'alphabet soup': ['alphabet soup', 'Campbell soup can']}, 3)
    assert chosen[0][1] == 'alphabet soup'


def test_variant_used_when_name_silent(monkeypatch):
    table = {'black bowl': (0, 0.0), 'dark ceramic bowl': (1, 0.9)}
    monkeypatch.setattr(perception, 'get_sam3', lambda: _Sam(table))
    chosen = perception._score_variants(np.zeros((4, 4, 3), np.uint8),
                                        {'black bowl': ['dark ceramic bowl']}, 3)
    assert chosen[0][1] == 'dark ceramic bowl'


def _mask(r0, r1, c0, c1):
    m = np.zeros((20, 20), bool)
    m[r0:r1, c0:c1] = True
    return m


def test_dedupe_keeps_task_name_on_shared_object():
    chosen = [(0.05, 'bbq sauce', (100.0, 100.0), _mask(2, 8, 2, 8)), (0.89, 'dark brown sauce bottle', (105.0, 102.0), _mask(2, 8, 3, 8)),
              (0.9, 'basket', (400.0, 200.0), _mask(12, 18, 12, 18))]
    out = perception._dedupe_chosen(chosen, instruction='pick up the bbq sauce and place it in the basket')
    assert out == ['bbq sauce', 'basket']
    assert perception._dedupe_chosen(chosen) == ['dark brown sauce bottle', 'basket']
    assert perception._dedupe_chosen(chosen, iou_min=0.5) == ['dark brown sauce bottle', 'basket']


def test_dedupe_keeps_a_part_inside_its_whole():
    whole = _mask(2, 18, 2, 18)     # the drawer
    part = _mask(9, 11, 9, 11)      # its handle: centroid inside the whole's, tiny IoU
    chosen = [(0.4, 'bottom drawer', (100.0, 100.0), whole), (0.7, 'bottom drawer handle', (105.0, 102.0), part)]
    assert perception._dedupe_chosen(chosen, instruction='open the bottom drawer', iou_min=0.5) == ['bottom drawer', 'bottom drawer handle']
    assert perception._dedupe_chosen(chosen, instruction='open the bottom drawer') == ['bottom drawer']   # official centroid rule
